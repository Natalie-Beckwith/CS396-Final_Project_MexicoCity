/*
 * Copyright (C) 2019, unclearness
 * All rights reserved.
 */

#include "vacancy/voxel_carver.h"

#include <array>
#include <iostream>

#include "vacancy/extract_voxel.h"
#include "vacancy/marching_cubes.h"
#include "vacancy/timer.h"

using std::cout;
using std::endl;

#define GPU1
// #define GPU
#ifdef GPU
#include "cuda_runtime.h"
#include "cuComplex.h"
#include "device_launch_parameters.h"
#endif

namespace {

inline float SdfInterpolationNn(const Eigen::Vector2f& image_p,
                                const vacancy::Image1f& sdf,
                                const Eigen::Vector2i& roi_min,
                                const Eigen::Vector2i& roi_max) {
  Eigen::Vector2i image_p_i(static_cast<int>(std::round(image_p.x())),
                            static_cast<int>(std::round(image_p.y())));

  // really need these?
  if (image_p_i.x() < roi_min.x()) {
    image_p_i.x() = roi_min.x();
  }
  if (image_p_i.y() < roi_min.y()) {
    image_p_i.y() = roi_min.y();
  }
  if (roi_max.x() < image_p_i.x()) {
    image_p_i.x() = roi_max.x();
  }
  if (roi_max.y() < image_p_i.y()) {
    image_p_i.y() = roi_max.y();
  }

  return sdf.at(image_p_i.x(), image_p_i.y(), 0);
}

inline float SdfInterpolationBiliner(const Eigen::Vector2f& image_p,
                                     const vacancy::Image1f& sdf,
                                     const Eigen::Vector2i& roi_min,
                                     const Eigen::Vector2i& roi_max) {
  std::array<int, 2> pos_min = {{0, 0}};
  std::array<int, 2> pos_max = {{0, 0}};
  pos_min[0] = static_cast<int>(std::floor(image_p[0]));
  pos_min[1] = static_cast<int>(std::floor(image_p[1]));
  pos_max[0] = pos_min[0] + 1;
  pos_max[1] = pos_min[1] + 1;

  // really need these?
  if (pos_min[0] < roi_min.x()) {
    pos_min[0] = roi_min.x();
  }
  if (pos_min[1] < roi_min.y()) {
    pos_min[1] = roi_min.y();
  }
  if (roi_max.x() < pos_max[0]) {
    pos_max[0] = roi_max.x();
  }
  if (roi_max.y() < pos_max[1]) {
    pos_max[1] = roi_max.y();
  }

  float local_u = image_p[0] - pos_min[0];
  float local_v = image_p[1] - pos_min[1];

  // bilinear interpolation of sdf
  float dist =
      (1.0f - local_u) * (1.0f - local_v) * sdf.at(pos_min[0], pos_min[1], 0) +
      local_u * (1.0f - local_v) * sdf.at(pos_max[0], pos_min[1], 0) +
      (1.0f - local_u) * local_v * sdf.at(pos_min[0], pos_max[1], 0) +
      local_u * local_v * sdf.at(pos_max[0], pos_max[1], 0);

  return dist;
}

inline void UpdateVoxelMax(vacancy::Voxel* voxel,
                           const vacancy::VoxelUpdateOption& option,
                           float sdf) {
  (void)option;
  if (sdf > voxel->sdf) {
    voxel->sdf = sdf;
    voxel->update_num++;
  }
}

inline void UpdateVoxelWeightedAverage(vacancy::Voxel* voxel,
                                       const vacancy::VoxelUpdateOption& option,
                                       float sdf) {
  const float& w = option.voxel_update_weight;
  const float inv_denom = 1.0f / (w * (voxel->update_num + 1));
  voxel->sdf = (w * voxel->update_num * voxel->sdf + w * sdf) * inv_denom;
  voxel->update_num++;
}
}  // namespace

namespace vacancy {

const float InvalidSdf::kVal = std::numeric_limits<float>::lowest();

void DistanceTransformL1(const Image1b& mask, const Eigen::Vector2i& roi_min,
                         const Eigen::Vector2i& roi_max, Image1f* dist) {
  dist->Init(mask.width(), mask.height(), 0.0f);

  // init inifinite inside mask
  for (int y = roi_min.y(); y <= roi_max.y(); y++) {
    for (int x = roi_min.x(); x <= roi_max.x(); x++) {
      if (mask.at(x, y, 0) != 255) {
        continue;
      }
      dist->at(x, y, 0) = std::numeric_limits<float>::max();
    }
  }

  // forward path
  for (int y = roi_min.y() + 1; y <= roi_max.y(); y++) {
    float up = dist->at(roi_min.x(), y - 1, 0);
    if (up < std::numeric_limits<float>::max()) {
      dist->at(roi_min.x(), y, 0) =
          std::min(up + 1.0f, dist->at(roi_min.x(), y, 0));
    }
  }
  for (int x = roi_min.x() + 1; x <= roi_max.x(); x++) {
    float left = dist->at(x - 1, roi_min.y(), 0);
    if (left < std::numeric_limits<float>::max()) {
      dist->at(x, roi_min.y(), 0) =
          std::min(left + 1.0f, dist->at(x, roi_min.y(), 0));
    }
  }
  for (int y = roi_min.y() + 1; y <= roi_max.y(); y++) {
    for (int x = roi_min.x() + 1; x <= roi_max.x(); x++) {
      float up = dist->at(x, y - 1, 0);
      float left = dist->at(x - 1, y, 0);
      float min_dist = std::min(up, left);
      if (min_dist < std::numeric_limits<float>::max()) {
        dist->at(x, y, 0) = std::min(min_dist + 1.0f, dist->at(x, y, 0));
      }
    }
  }

  // backward path
  for (int y = roi_max.y() - 1; roi_min.y() <= y; y--) {
    float down = dist->at(roi_max.x(), y + 1, 0);
    if (down < std::numeric_limits<float>::max()) {
      dist->at(roi_max.x(), y, 0) =
          std::min(down + 1.0f, dist->at(roi_max.x(), y, 0));
    }
  }
  for (int x = roi_max.x() - 1; roi_min.x() <= x; x--) {
    float right = dist->at(x + 1, roi_max.y(), 0);
    if (right < std::numeric_limits<float>::max()) {
      dist->at(x, roi_max.y(), 0) =
          std::min(right + 1.0f, dist->at(x, roi_max.y(), 0));
    }
  }
  for (int y = roi_max.y() - 1; roi_min.y() <= y; y--) {
    for (int x = roi_max.x() - 1; roi_min.x() <= x; x--) {
      float down = dist->at(x, y + 1, 0);
      float right = dist->at(x + 1, y, 0);
      float min_dist = std::min(down, right);
      if (min_dist < std::numeric_limits<float>::max()) {
        dist->at(x, y, 0) = std::min(min_dist + 1.0f, dist->at(x, y, 0));
      }
    }
  }
}

void MakeSignedDistanceField(const Image1b& mask,
                             const Eigen::Vector2i& roi_min,
                             const Eigen::Vector2i& roi_max, Image1f* dist,
                             bool minmax_normalize, bool use_truncation,
                             float truncation_band) {
  Image1f* negative_dist = dist;
  DistanceTransformL1(mask, roi_min, roi_max, negative_dist);
  for (int y = roi_min.y(); y <= roi_max.y(); y++) {
    for (int x = roi_min.x(); x <= roi_max.x(); x++) {
      if (negative_dist->at(x, y, 0) > 0) {
        negative_dist->at(x, y, 0) *= -1;
      }
    }
  }

  Image1b inv_mask(mask);
  for (int y = roi_min.y(); y <= roi_max.y(); y++) {
    for (int x = roi_min.x(); x <= roi_max.x(); x++) {
      if (inv_mask.at(x, y, 0) == 255) {
        inv_mask.at(x, y, 0) = 0;
      } else {
        inv_mask.at(x, y, 0) = 255;
      }
    }
  }

  Image1f positive_dist;
  DistanceTransformL1(inv_mask, roi_min, roi_max, &positive_dist);
  for (int y = roi_min.y(); y <= roi_max.y(); y++) {
    for (int x = roi_min.x(); x <= roi_max.x(); x++) {
      if (inv_mask.at(x, y, 0) == 255) {
        dist->at(x, y, 0) = positive_dist.at(x, y, 0);
      }
    }
  }

  if (minmax_normalize) {
    // Outside of roi is set to 0, so does not affect min/max
    float max_dist =
        *std::max_element(dist->data().begin(), dist->data().end());
    float min_dist =
        *std::min_element(dist->data().begin(), dist->data().end());
    float abs_max = std::max(std::abs(max_dist), std::abs(min_dist));

    if (abs_max > std::numeric_limits<float>::min()) {
      float norm_factor = 1.0f / abs_max;

      for (int y = roi_min.y(); y <= roi_max.y(); y++) {
        for (int x = roi_min.x(); x <= roi_max.x(); x++) {
          dist->at(x, y, 0) *= norm_factor;
        }
      }
    }
  }

  // truncation process same to KinectFusion
  if (use_truncation) {
    for (int y = roi_min.y(); y <= roi_max.y(); y++) {
      for (int x = roi_min.x(); x <= roi_max.x(); x++) {
        float& d = dist->at(x, y, 0);
        if (-truncation_band >= d) {
          d = InvalidSdf::kVal;
        } else {
          d = std::min(1.0f, d / truncation_band);
        }
      }
    }
  }
}

void SignedDistance2Color(const Image1f& sdf, Image3b* vis_sdf,
                          float min_negative_d, float max_positive_d) {
  assert(min_negative_d < 0);
  assert(0 < max_positive_d);
  assert(vis_sdf != nullptr);

  vis_sdf->Init(sdf.width(), sdf.height());

  for (int y = 0; y < vis_sdf->height(); y++) {
    for (int x = 0; x < vis_sdf->width(); x++) {
      auto d = sdf.at(x, y, 0);

      if (d > 0) {
        float norm_inv_dist = (max_positive_d - d) / max_positive_d;
        norm_inv_dist = std::min(std::max(norm_inv_dist, 0.0f), 1.0f);
        vis_sdf->at(x, y, 0) = static_cast<uint8_t>(255);
        vis_sdf->at(x, y, 1) = static_cast<uint8_t>(255 * norm_inv_dist);
        vis_sdf->at(x, y, 2) = static_cast<uint8_t>(255 * norm_inv_dist);

      } else {
        float norm_inv_dist = (d - min_negative_d) / (-min_negative_d);
        norm_inv_dist = std::min(std::max(norm_inv_dist, 0.0f), 1.0f);
        vis_sdf->at(x, y, 0) = static_cast<uint8_t>(255 * norm_inv_dist);
        vis_sdf->at(x, y, 1) = static_cast<uint8_t>(255 * norm_inv_dist);
        vis_sdf->at(x, y, 2) = static_cast<uint8_t>(255);
      }
    }
  }
}

Voxel::Voxel() {}
Voxel::~Voxel() {}

VoxelGrid::VoxelGrid() {}

VoxelGrid::~VoxelGrid() {}

bool VoxelGrid::Init(const Eigen::Vector3f& bb_max,
                     const Eigen::Vector3f& bb_min, float resolution) {
  if (resolution < std::numeric_limits<float>::min()) {
    LOGE("resolution must be positive %f\n", resolution);
    return false;
  }
  if (bb_max.x() <= bb_min.x() || bb_max.y() <= bb_min.y() ||
      bb_max.z() <= bb_min.z()) {
    LOGE("input bounding box is invalid\n");
    return false;
  }

  bb_max_ = bb_max;
  bb_min_ = bb_min;
  resolution_ = resolution;

  Eigen::Vector3f diff = bb_max_ - bb_min_;

  for (int i = 0; i < 3; i++) {
    voxel_num_[i] = static_cast<int>(diff[i] / resolution_);
  }

  if (voxel_num_.x() * voxel_num_.y() * voxel_num_.z() >
      std::numeric_limits<int>::max()) {
    LOGE("too many voxels\n");
    return false;
  }

  xy_slice_num_ = voxel_num_[0] * voxel_num_[1];

  int voxel_size = voxel_num_.x() * voxel_num_.y() * voxel_num_.z();
  voxels_.clear();
  voxels_.resize(voxel_size);

  float offset = resolution_ * 0.5f;

#if defined(_OPENMP) && defined(VACANCY_USE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
  for (int z = 0; z < voxel_num_.z(); z++) {
    float z_pos = diff.z() * (static_cast<float>(z) /
                              static_cast<float>(voxel_num_.z())) +
                  bb_min_.z() + offset;

    for (int y = 0; y < voxel_num_.y(); y++) {
      float y_pos = diff.y() * (static_cast<float>(y) /
                                static_cast<float>(voxel_num_.y())) +
                    bb_min_.y() + offset;
      for (int x = 0; x < voxel_num_.x(); x++) {
        float x_pos = diff.x() * (static_cast<float>(x) /
                                  static_cast<float>(voxel_num_.x())) +
                      bb_min_.x() + offset;

        Voxel* voxel = get_ptr(x, y, z);
        voxel->index.x() = x;
        voxel->index.y() = y;
        voxel->index.z() = z;

        voxel->id = z * xy_slice_num_ + (y * voxel_num_.x() + x);

        voxel->pos.x() = x_pos;
        voxel->pos.y() = y_pos;
        voxel->pos.z() = z_pos;

        voxel->sdf = InvalidSdf::kVal;
      }
    }
  }

  return true;
}

const Eigen::Vector3i& VoxelGrid::voxel_num() const { return voxel_num_; }

const Voxel& VoxelGrid::get(int x, int y, int z) const {
  return voxels_[z * xy_slice_num_ + (y * voxel_num_.x() + x)];
}

Voxel* VoxelGrid::get_ptr(int x, int y, int z) {
  return &voxels_[z * xy_slice_num_ + (y * voxel_num_.x() + x)];
}

float VoxelGrid::resolution() const { return resolution_; }

void VoxelGrid::ResetOnSurface() {
  for (Voxel& v : voxels_) {
    v.on_surface = false;
  }
}

bool VoxelGrid::initialized() const { return !voxels_.empty(); }

VoxelCarver::VoxelCarver() {}

VoxelCarver::~VoxelCarver() {}

VoxelCarver::VoxelCarver(VoxelCarverOption option) { set_option(option); }

void VoxelCarver::set_option(VoxelCarverOption option) { option_ = option; }

bool VoxelCarver::Init() {
  if (option_.update_option.voxel_max_update_num < 1) {
    LOGE("voxel_max_update_num must be positive");
    return false;
  }
  if (option_.update_option.voxel_update_weight <
      std::numeric_limits<float>::min()) {
    LOGE("voxel_update_weight must be positive");
    return false;
  }
  if (option_.update_option.truncation_band <
      std::numeric_limits<float>::min()) {
    LOGE("truncation_band must be positive");
    return false;
  }
  voxel_grid_ = std::make_unique<VoxelGrid>();

  bool result = voxel_grid_->Init(option_.bb_max, option_.bb_min, option_.resolution);

  if(result == false){
    return result;
  }

#ifdef GPU1  
  // @Natalie-Beckwith 2026: Resize the copies
  const Eigen::Vector3i& voxel_num = voxel_grid_->voxel_num();
  int voxel_size = voxel_num.x() * voxel_num.y() * voxel_num.z();
  _v_pos_x.resize(voxel_size);
  _v_pos_y.resize(voxel_size);
  _v_pos_z.resize(voxel_size);
  _v_update_num.resize(voxel_size);
  _v_sdf.resize(voxel_size);
  _v_outside.resize(voxel_size);

  // @Natalie-Beckwith 2026: Make the copies
  int i = 0; // index in the flat arrary
  for (int z = 0; z < voxel_num.z(); z++) {
    for (int y = 0; y < voxel_num.y(); y++) {
      for (int x = 0; x < voxel_num.x(); x++) {
        Voxel* voxel = voxel_grid_->get_ptr(x, y, z);

        _v_pos_x[i] = voxel->pos.x();
        _v_pos_y[i] = voxel->pos.y();
        _v_pos_z[i] = voxel->pos.z();
        _v_update_num[i] = voxel->update_num;
        _v_sdf[i] = voxel->sdf;
        _v_outside[i] = voxel->outside;
        i++;
      }
    }
  }
#endif
 
  return result;
}

bool VoxelCarver::Carve(const Camera& camera, const Image1b& silhouette,
                        const Eigen::Vector2i& roi_min,
                        const Eigen::Vector2i& roi_max, Image1f* sdf) {
  if (!voxel_grid_->initialized()) {
    LOGE("VoxelCarver::Carve voxel grid has not been initialized\n");
    return false;
  }

  Timer<> timer;
  timer.Start();
  // make signed distance field
  MakeSignedDistanceField(silhouette, roi_min, roi_max, sdf,
                          option_.sdf_minmax_normalize,
                          option_.update_option.use_truncation,
                          option_.update_option.truncation_band);
  timer.End();
  LOGI("VoxelCarver::Carve make SDF %02f\n", timer.elapsed_msec());

  // Natalie-Beckwith 2026: Copying values back into original voxel grid
#ifdef GPU1 
   cout << "Natalie's CPU Carve" << endl;
   bool result = CarveCUDA(camera, roi_min, roi_max, *sdf);
   const Eigen::Vector3i& voxel_num = voxel_grid_->voxel_num();

  int i = 0; // index in the flat arrary
    for (int z = 0; z < voxel_num.z(); z++) {
      for (int y = 0; y < voxel_num.y(); y++) {
        for (int x = 0; x < voxel_num.x(); x++) {
          Voxel* voxel = voxel_grid_->get_ptr(x, y, z);

          voxel->pos.x() = _v_pos_x[i];
          voxel->pos.y() = _v_pos_y[i];
          voxel->pos.z() = _v_pos_z[i];
          voxel->update_num = _v_update_num[i];
          voxel->sdf = _v_sdf[i];
          voxel->outside = _v_outside[i];
          i++;
        }
      }
    }
#else
  cout << "OG CPU Carve" << endl;
  bool result = Carve(camera, roi_min, roi_max, *sdf);
#endif
    return result;
}

bool VoxelCarver::Carve(const Camera& camera, const Eigen::Vector2i& roi_min,
                        const Eigen::Vector2i& roi_max, const Image1f& sdf) {
  Timer<> timer;
  std::function<float(const Eigen::Vector2f&, const vacancy::Image1f&,
                      const Eigen::Vector2i&, const Eigen::Vector2i&)>
      interpolate_sdf;
  if (option_.update_option.sdf_interp == SdfInterpolation::kNn) {
    interpolate_sdf = SdfInterpolationNn;
  } else if (option_.update_option.sdf_interp == SdfInterpolation::kBilinear) {
    interpolate_sdf = SdfInterpolationBiliner;
  }

  std::function<void(Voxel*, const VoxelUpdateOption&, float)> update_voxel;
  if (option_.update_option.voxel_update == VoxelUpdate::kMax) {
    update_voxel = UpdateVoxelMax;
  } else if (option_.update_option.voxel_update ==
             VoxelUpdate::kWeightedAverage) {
    update_voxel = UpdateVoxelWeightedAverage;
  }

  timer.Start();
  // @Natalie-Beckwith 2026: Looking for the maximum Signed Distance Function (SDF) value in the image
  // SDF: A function that gives the distance from a point to the nearest surface, with the sign indicating
  // whether the point is inside or outside the surface.
  const float max_sdf = *std::max_element(sdf.data().begin(), sdf.data().end());
  const Eigen::Vector3i& voxel_num = voxel_grid_->voxel_num();
  const Eigen::Affine3f& w2c = camera.w2c().cast<float>();
  // @Natalie-Beckwith 2026: _OPENMP is an implementation for multi-threading on Macs
  // Because of this, we could implement this for loop with CUDA:
#if defined(_OPENMP) && defined(VACANCY_USE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
// @Natalie-Beckwith 2026: voxel is a 3D pixel
  for (int z = 0; z < voxel_num.z(); z++) {
    for (int y = 0; y < voxel_num.y(); y++) {
      for (int x = 0; x < voxel_num.x(); x++) {
        Voxel* voxel = voxel_grid_->get_ptr(x, y, z); // @Natalie-Beckwith 2026: gets the individual voxel

        if (voxel->outside ||
          // @Natalie-Beckwith 2026: update_num is the number of times the voxel has been updated
          // If it is greater than the maximum number of updates (the 2D images from diff angles), we skip this voxel
            voxel->update_num > option_.update_option.voxel_max_update_num) {
          continue;
        }

        // @Natalie-Beckwith 2026: There is a way for Eigen to work on CUDA, put there could be issues
        // Info from: https://docs.w3cub.com/eigen3/topiccuda.html
        Eigen::Vector2f image_p_f;
        // @Natalie-Beckwith 2026: Transform the voxel position from world coordinates to camera coordinates
        // Matrix multiplication
        Eigen::Vector3f voxel_pos_c = w2c * voxel->pos;

        // skip if the voxel is in the back of the camera
        if (voxel_pos_c.z() < 0) {
          continue;
        }

        // @Natalie-Beckwith 2026: Project the voxel position to the image plane
        camera.Project(voxel_pos_c, &image_p_f);

        float dist = InvalidSdf::kVal;

        // @Natalie-Beckwith 2026: If the projected voxel position is outside of the region of interest (ROI)
        // in the image, we handle it based on the update_outside option
        if (image_p_f.x() < roi_min.x() || image_p_f.y() < roi_min.y() ||
            roi_max.x() < image_p_f.x() || roi_max.y() < image_p_f.y()) {
          if (option_.update_option.update_outside ==
              UpdateOutsideImage::kNone) {
            continue;
          // @Natalie-Beckwith 2026: If the update_outside option is set to kMax,
          // we assign the maximum SDF value to the distance
          } else if (option_.update_option.update_outside ==
                     UpdateOutsideImage::kMax) {
            dist = max_sdf;
          }
        // @Natalie-Beckwith 2026: If the update_outside option is not set to kNone or kMax, we skip this voxel
          else {
            continue;
          }
        // @Natalie-Beckwith 2026: If the projected voxel position is within the ROI,
        // we interpolate the SDF value at that position
        } else {
          dist = interpolate_sdf(image_p_f, sdf, roi_min, roi_max);
        }

        // skip if dist is truncated
        if (option_.update_option.use_truncation && dist < -1.0f) {
          continue;
        }

        // @Natalie-Beckwith 2026: If the voxel has not been updated yet (update_num < 1),
        // we set its SDF value to the interpolated distance and increment the update count
        if (voxel->update_num < 1) {
          voxel->sdf = dist;
          voxel->update_num++;
          continue;
        }

        // @Natalie-Beckwith 2026: Otherwise, we call the update_voxel function to update
        // the voxel's SDF value based on the specified update option (max or weighted average).
        update_voxel(voxel, option_.update_option, dist);
      }
    }
  }
  timer.End();
  LOGI("VoxelCarver::Carve main loop %02f\n", timer.elapsed_msec());

  return true;
}

#ifdef GPU 
__device__
#endif
float SdfInterpolationNnCUDA(float image_p_x, float image_p_y, 
  // @Natalie-Beckwith 2026: sdf is a 1D array of floats, representing the SDF values in the image
  const float* sdf, int sdf_width,
  int roi_min_x, int roi_min_y,
  int roi_max_x, int roi_max_y)
  {
    // @Natalie-Beckwith 2026: interpalation of sdf using nearest neighbor
    int image_p_i_x = static_cast<int>(std::round(image_p_x));
    int image_p_i_y = static_cast<int>(std::round(image_p_y));
    
    // really need these?
    if (image_p_i_x < roi_min_x) {
      image_p_i_x = roi_min_x;
    }
    if (image_p_i_y < roi_min_y) {
      image_p_i_y = roi_min_y;
    }
    if (roi_max_x < image_p_i_x) {
      image_p_i_x = roi_max_x;
    }
    if (roi_max_y < image_p_i_y) {
      image_p_i_y = roi_max_y;
    }
    // @Natalie-Beckwith 2026: sdf_width = number of pixels in each row
    // We are calculating the offset in the 1D array based on the 2D coordinates
    // since every element in 2D array is stored in 1D array
    int offset = image_p_i_x + image_p_i_y * sdf_width;

    return sdf[offset];
  }

  // @Natalie-Beckwith 2026: TODO implement this
  // inline float SdfInterpolationBilinearFlat(float image_p_x, float image_p_y,
  //   const float* sdf_image, int sdf_width,
  //   int roi_min_x, int roi_min_y,
  //   int roi_max_x, int roi_max_y) {

  // }

  // @Natalie-Beckwith 2026: update the voxel's SDF value if the new SDF value is greater than the current one
#ifdef GPU 
__device__
#endif
void UpdateVoxelMaxCUDA(float& v_sdf, float sdf, int& v_update_num) {
  if (sdf > v_sdf)
  {
    v_sdf = sdf;
    v_update_num++;
  }
}

// @Natalie-Beckwith 2026: Function for projectection of a 3D point in camera coordinates to 2D image coordinates
#ifdef GPU 
__device__
#endif
void CameraProjectCUDA(const float* camera_p,
                       float* image_p, 
                       const float* focal_length, 
                       const float* principal_point) {
  image_p[0] = focal_length[0] / camera_p[2] * camera_p[0] + principal_point[0];
  image_p[1] = focal_length[1] / camera_p[2] * camera_p[1] + principal_point[1];
}

#ifdef GPU

// @Natalie-Beckwith 2026: Implemented CUDA Carve function

__global__ void CarveGPU(int total_num_voxel, int* outside, float* v_pos_x,
                        float* v_pos_y, float* v_pos_z, float* v_sdf, int* v_update_num,
                        int voxel_max_update_num, const float* focal_length, const float* principal_point, 
                        int update_outside, bool use_truncation, int voxel_update,
                        int roi_max_x, int roi_max_y, int roi_min_x, int roi_min_y,
                        float max_sdf, int sdf_interp, int sdf_width, int sdf_height,
                        const float* img_sdf, const float* w2c_matrix)
{
  // @Natalie-Beckwith 2026:
  // code from: https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html#thread-and-grid-index-intrinsics
  // block dimensions + max num threads per block * current block ID
  // map w/out ID overlap
  // i represents the index of the flat 1D array (bin number)
  int i = threadIdx.x + blockDim.x * blockIdx.x;


     // @Natalie-Beckwith 2026: TODO: make arrays to hold x, y, z, coords

  for(int i = 0; i < total_num_voxel; i++)
  // for (int z = 0; z < voxel_num.z(); z++) {
  //   for (int y = 0; y < voxel_num.y(); y++) {
  //     for (int x = 0; x < voxel_num.x(); x++)
  {
        // Voxel* voxel = voxel_grid_->get_ptr(); // @Natalie-Beckwith 2026: Gets the individual voxel

//        if (voxel->outside ||
        if (outside[i] ||
          // @Natalie-Beckwith 2026: update_num is the number of times the voxel has been updated
          // If it is greater than the maximum number of updates (the 2D images from diff angles), we skip this voxel
//            voxel->update_num > option_.update_option.voxel_max_update_num) {
            v_update_num[i] > voxel_max_update_num) {
              continue;
        }

        // @Natalie-Beckwith 2026: There is a way for Eigen to work on CUDA, put there could be issues
        // Info from: https://docs.w3cub.com/eigen3/topiccuda.html
        // https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#built-in-types
        // float2 image_p_f;
        // @Natalie-Beckwith 2026: Transform the voxel position from world coordinates to camera coordinates
        // Matrix multiplication
        
        // float3 voxel_pos_c;
//        Eigen::Vector3f voxel_pos_c = w2c * voxel->pos;
        // do the long matrix multiply
        // Eigen::Vector3f pos (v_pos_x[i], v_pos_y[i], v_pos_z[i]);
        /* @Natalie-Beckwith 2026:
        Eigen stores values in col major order by default, info found from: https://libeigen.gitlab.io/eigen/docs-3.0/TopicStorageOrders.html
        4X4 matrix multiply == w2c
        00 04 08 12           v_x
        01 05 09 13     *     v_y
        02 06 10 14           v_z
        03 07 11 15            1

        float [4] =

        0: 0*v_x + 1*v_y + 2*v_z + 3*1
        1: 4*v_x + 5*v_y + 6*v_z + 7*1
        2: 8*v_x + 9*v_y + 10*v_z + 11*1
        3: 12*v_x + 13*v_y + 14*v_z + 15*1
        
        */

        // @Natalie-Beckwith 2026: 
        float voxel_pos_c2[4]; 
        
        voxel_pos_c2[0] = w2c_matrix[0] * v_pos_x[i] + w2c_matrix[4] * v_pos_y[i] + w2c_matrix[8] * v_pos_z[i] + w2c_matrix[12];
        voxel_pos_c2[1] = w2c_matrix[1] * v_pos_x[i] + w2c_matrix[5] * v_pos_y[i] + w2c_matrix[9] * v_pos_z[i] + w2c_matrix[13];
        voxel_pos_c2[2] = w2c_matrix[2] * v_pos_x[i] + w2c_matrix[6] * v_pos_y[i] + w2c_matrix[10] * v_pos_z[i] + w2c_matrix[14];
        // @Natalie-Beckwith 2026: Don't need this last row?
        // voxel_pos_c[3] = w2c_matrix[10] * v_pos_x[i] +  w2c_matrix[11] * v_pos_x[i] + w2c_matrix[12] * v_pos_x[i];

        //  @Natalie-Beckwith 2026: w2c is typedef Eigen: : Transform<float, 3, 2> Eigen:: Affine3f, so 3x2 matrix
        // @Natalie-Beckwith 2026: multiplying W2C by voxel position to get its camera coordinates
        // Eigen::Vector3f voxel_pos_c =  w2c * pos;

        // skip if the voxel is in the back of the camera
        if (voxel_pos_c2[2] < 0) {
          continue;
        }
        
        //Eigen::Vector2f image_p_f;
        // @Natalie-Beckwith 2026: Project voxel position to the image plane
        float image_p_f2 [2];

        // @Natalie-Beckwith 2026: Project the voxel position to the image plane
        // camera.Project(voxel_pos_c, &image_p_f);
        CameraProjectCUDA(voxel_pos_c2, image_p_f2, focal_length, principal_point);

        float dist = InvalidSdf::kVal;

        // @Natalie-Beckwith 2026: If the projected voxel position is outside of the region of interest (ROI)
        // in the image, we handle it based on the update_outside option
 //       if (image_p_f.x() < roi_min.x() || image_p_f.y() < roi_min.y() ||
 //           roi_max.x() < image_p_f.x() || roi_max.y() < image_p_f.y()) {
          if (image_p_f2[0] < roi_min_x || image_p_f2[1] < roi_min_y ||
              roi_max_x < image_p_f2[0] || roi_max_y < image_p_f2[1]) {
 
//            if (option_.update_option.update_outside ==
//                UpdateOutsideImage::kNone) {              
          // @Natalie-Beckwith 2026: If the update_outside option is set to kMax,
          // we assign the maximum SDF value to the distance
          if (update_outside == 0) { //  kNone = 0,  // Do nothing
              continue;
        //} else if (option_.update_option.update_outside ==
          } else if (update_outside == 1){ //kMax = 1 
//          UpdateOutsideImage::kMax) {
            dist = max_sdf;
          }
        // @Natalie-Beckwith 2026: If the update_outside option is not set to kNone or kMax, we skip this voxel
          else {
            continue;
          }
        // @Natalie-Beckwith 2026: If the projected voxel position is within the ROI,
        // we interpolate the SDF value at that position
        } else {
//          dist = interpolate_sdf(image_p_f, sdf, roi_min, roi_max);
// TODO Bilinear 
          if (sdf_interp == 0) { // SdfInterpolation::kNn
              dist = SdfInterpolationNnCUDA(image_p_f2[0], image_p_f2[1], img_sdf, sdf_width,
                roi_min_x, roi_min_y,
                roi_max_x, roi_max_y); 
          }
          else  // SdfInterpolation::kBilinear
          {
//            dist = SdfInterpolationBilinearFlat(image_p_f.x(), image_p_f.y(), sdf_width,
 //             roi_min_x, roi_min_y,
 //             roi_max_x, roi_max_y);
            dist = SdfInterpolationNnCUDA(image_p_f2[0], image_p_f2[1], img_sdf, sdf_width,
              roi_min_x, roi_min_y,
              roi_max_x, roi_max_y);  
          }
        }

        // skip if dist is truncated
//        if (option_.update_option.use_truncation && dist < -1.0f) {
        if (use_truncation && dist < -1.0f) {
            continue;
        }

        // @Natalie-Beckwith 2026: If the voxel has not been updated yet (update_num < 1),
        // we set its SDF value to the interpolated distance and increment the update count
//        if (voxel->update_num < 1) {
        if (v_update_num[i] < 1) {
 //         voxel->sdf = dist;
          v_sdf[i] = dist;
//          voxel->update_num++;
          v_update_num[i]++;
          continue;
        }

// @Natalie-Beckwith 2026: Otherwise, we call the update_voxel function to update
// the voxel's SDF value based on the specified update option (max or weighted average).
// update_voxel(voxel, option_.update_option, dist);

      if (voxel_update == 1) { //kWeightedAverage = 1 
        // const float& w = option.voxel_update_weight;
        // const float inv_denom = 1.0f / (w * (voxel->update_num + 1));
        // voxel->sdf = (w * voxel->update_num * voxel->sdf + w * sdf) * inv_denom;
        // voxel->update_num++;

        // TODO: implement weighted average
        // UpdateVoxelWeightedAverage
        UpdateVoxelMaxCUDA(v_sdf[i], dist, v_update_num[i]);

      }
      else //kMax = 0, 
      {
        UpdateVoxelMaxCUDA(v_sdf[i], dist, v_update_num[i]);
    }
  }
}

#endif

// @Natalie-Beckwith 2026: total_num_voxel, v_pos_x, v_pos_y, and v_pos_z, v_sdf, v_update_num
// @Natalie-Beckwith 2026: focal_length, principal_point, update_outside, use_truncation, voxel_update
// @Natalie-Beckwith 2026: size = width * height (num float elements)
void CarveCUDAInner(int total_num_voxel, int* outside, float* v_pos_x,
                    float* v_pos_y, float* v_pos_z, float* v_sdf, int* v_update_num,
                    int voxel_max_update_num, const float* focal_length, const float* principal_point, 
                    int update_outside, bool use_truncation, int voxel_update,
                    int roi_max_x, int roi_max_y, int roi_min_x, int roi_min_y,
                    float max_sdf, int sdf_interp, int sdf_width, int sdf_height, const float* img_sdf, const float* w2c_matrix)
{
  // @Natalie-Beckwith 2026: TODO: make arrays to hold x, y, z, coords

  for(int i = 0; i < total_num_voxel; i++)
  // for (int z = 0; z < voxel_num.z(); z++) {
  //   for (int y = 0; y < voxel_num.y(); y++) {
  //     for (int x = 0; x < voxel_num.x(); x++)
  {
        // Voxel* voxel = voxel_grid_->get_ptr(); // @Natalie-Beckwith 2026: Gets the individual voxel

//        if (voxel->outside ||
        if (outside[i] ||
          // @Natalie-Beckwith 2026: update_num is the number of times the voxel has been updated
          // If it is greater than the maximum number of updates (the 2D images from diff angles), we skip this voxel
//            voxel->update_num > option_.update_option.voxel_max_update_num) {
            v_update_num[i] > voxel_max_update_num) {
              continue;
        }

        // @Natalie-Beckwith 2026: There is a way for Eigen to work on CUDA, put there could be issues
        // Info from: https://docs.w3cub.com/eigen3/topiccuda.html
        // https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#built-in-types
        // float2 image_p_f;
        // @Natalie-Beckwith 2026: Transform the voxel position from world coordinates to camera coordinates
        // Matrix multiplication
        
        // float3 voxel_pos_c;
//        Eigen::Vector3f voxel_pos_c = w2c * voxel->pos;
        // do the long matrix multiply
        // Eigen::Vector3f pos (v_pos_x[i], v_pos_y[i], v_pos_z[i]);
        /* @Natalie-Beckwith 2026:
        Eigen stores values in col major order by default, info found from: https://libeigen.gitlab.io/eigen/docs-3.0/TopicStorageOrders.html
        4X4 matrix multiply == w2c
        00 04 08 12           v_x
        01 05 09 13     *     v_y
        02 06 10 14           v_z
        03 07 11 15            1

        float [4] =

        0: 0*v_x + 1*v_y + 2*v_z + 3*1
        1: 4*v_x + 5*v_y + 6*v_z + 7*1
        2: 8*v_x + 9*v_y + 10*v_z + 11*1
        3: 12*v_x + 13*v_y + 14*v_z + 15*1
        
        */

        // @Natalie-Beckwith 2026: 
        float voxel_pos_c2[4]; 
        
        voxel_pos_c2[0] = w2c_matrix[0] * v_pos_x[i] + w2c_matrix[4] * v_pos_y[i] + w2c_matrix[8] * v_pos_z[i] + w2c_matrix[12];
        voxel_pos_c2[1] = w2c_matrix[1] * v_pos_x[i] + w2c_matrix[5] * v_pos_y[i] + w2c_matrix[9] * v_pos_z[i] + w2c_matrix[13];
        voxel_pos_c2[2] = w2c_matrix[2] * v_pos_x[i] + w2c_matrix[6] * v_pos_y[i] + w2c_matrix[10] * v_pos_z[i] + w2c_matrix[14];
        // @Natalie-Beckwith 2026: Don't need this last row?
        // voxel_pos_c[3] = w2c_matrix[10] * v_pos_x[i] +  w2c_matrix[11] * v_pos_x[i] + w2c_matrix[12] * v_pos_x[i];

        //  @Natalie-Beckwith 2026: w2c is typedef Eigen: : Transform<float, 3, 2> Eigen:: Affine3f, so 3x2 matrix
        // @Natalie-Beckwith 2026: multiplying W2C by voxel position to get its camera coordinates
        // Eigen::Vector3f voxel_pos_c =  w2c * pos;

        // skip if the voxel is in the back of the camera
        if (voxel_pos_c2[2] < 0) {
          continue;
        }
        
        //Eigen::Vector2f image_p_f;
        // @Natalie-Beckwith 2026: Project voxel position to the image plane
        float image_p_f2 [2];

        // @Natalie-Beckwith 2026: Project the voxel position to the image plane
        // camera.Project(voxel_pos_c, &image_p_f);
        CameraProjectCUDA(voxel_pos_c2, image_p_f2, focal_length, principal_point);

        float dist = InvalidSdf::kVal;

        // @Natalie-Beckwith 2026: If the projected voxel position is outside of the region of interest (ROI)
        // in the image, we handle it based on the update_outside option
 //       if (image_p_f.x() < roi_min.x() || image_p_f.y() < roi_min.y() ||
 //           roi_max.x() < image_p_f.x() || roi_max.y() < image_p_f.y()) {
          if (image_p_f2[0] < roi_min_x || image_p_f2[1] < roi_min_y ||
              roi_max_x < image_p_f2[0] || roi_max_y < image_p_f2[1]) {
 
//            if (option_.update_option.update_outside ==
//                UpdateOutsideImage::kNone) {              
          // @Natalie-Beckwith 2026: If the update_outside option is set to kMax,
          // we assign the maximum SDF value to the distance
          if (update_outside == 0) { //  kNone = 0,  // Do nothing
              continue;
        //} else if (option_.update_option.update_outside ==
          } else if (update_outside == 1){ //kMax = 1 
//          UpdateOutsideImage::kMax) {
            dist = max_sdf;
          }
        // @Natalie-Beckwith 2026: If the update_outside option is not set to kNone or kMax, we skip this voxel
          else {
            continue;
          }
        // @Natalie-Beckwith 2026: If the projected voxel position is within the ROI,
        // we interpolate the SDF value at that position
        } else {
//          dist = interpolate_sdf(image_p_f, sdf, roi_min, roi_max);
// TODO Bilinear 
          if (sdf_interp == 0) { // SdfInterpolation::kNn
              dist = SdfInterpolationNnCUDA(image_p_f2[0], image_p_f2[1], img_sdf, sdf_width,
                roi_min_x, roi_min_y,
                roi_max_x, roi_max_y); 
          }
          else  // SdfInterpolation::kBilinear
          {
//            dist = SdfInterpolationBilinearFlat(image_p_f.x(), image_p_f.y(), sdf_width,
 //             roi_min_x, roi_min_y,
 //             roi_max_x, roi_max_y);
            dist = SdfInterpolationNnCUDA(image_p_f2[0], image_p_f2[1], img_sdf, sdf_width,
              roi_min_x, roi_min_y,
              roi_max_x, roi_max_y);  
          }
        }

        // skip if dist is truncated
//        if (option_.update_option.use_truncation && dist < -1.0f) {
        if (use_truncation && dist < -1.0f) {
            continue;
        }

        // @Natalie-Beckwith 2026: If the voxel has not been updated yet (update_num < 1),
        // we set its SDF value to the interpolated distance and increment the update count
//        if (voxel->update_num < 1) {
        if (v_update_num[i] < 1) {
 //         voxel->sdf = dist;
          v_sdf[i] = dist;
//          voxel->update_num++;
          v_update_num[i]++;
          continue;
        }


// @Natalie-Beckwith 2026: Otherwise, we call the update_voxel function to update
// the voxel's SDF value based on the specified update option (max or weighted average).
// update_voxel(voxel, option_.update_option, dist);

      if (voxel_update == 1) { //kWeightedAverage = 1 
        // const float& w = option.voxel_update_weight;
        // const float inv_denom = 1.0f / (w * (voxel->update_num + 1));
        // voxel->sdf = (w * voxel->update_num * voxel->sdf + w * sdf) * inv_denom;
        // voxel->update_num++;

        // TODO: implement weighted average
        // UpdateVoxelWeightedAverage
        UpdateVoxelMaxCUDA(v_sdf[i], dist, v_update_num[i]);

      }
      else //kMax = 0, 
      {
        UpdateVoxelMaxCUDA(v_sdf[i], dist, v_update_num[i]);
    }
  }
}

bool VoxelCarver::CarveCUDA(const Camera& camera, const Eigen::Vector2i& roi_min,
                            const Eigen::Vector2i& roi_max, const Image1f& sdf) {
  Timer<> timer;
  std::function<float(const Eigen::Vector2f&, const vacancy::Image1f&,
                      const Eigen::Vector2i&, const Eigen::Vector2i&)>
      interpolate_sdf;
  if (option_.update_option.sdf_interp == SdfInterpolation::kNn) {
    interpolate_sdf = SdfInterpolationNn;
  } else if (option_.update_option.sdf_interp == SdfInterpolation::kBilinear) {
    interpolate_sdf = SdfInterpolationBiliner;
  }

  std::function<void(Voxel*, const VoxelUpdateOption&, float)> update_voxel;
  if (option_.update_option.voxel_update == VoxelUpdate::kMax) {
    update_voxel = UpdateVoxelMax;
  } else if (option_.update_option.voxel_update ==
             VoxelUpdate::kWeightedAverage) {
    update_voxel = UpdateVoxelWeightedAverage;
  }

  timer.Start();
  // @Natalie-Beckwith 2026: Looking for the maximum Signed Distance Function (SDF) value in the image
  // SDF: A function that gives the distance from a point to the nearest surface, with the sign indicating
  // whether the point is inside or outside the surface.
  const float max_sdf = *std::max_element(sdf.data().begin(), sdf.data().end());
  const Eigen::Vector3i& voxel_num = voxel_grid_->voxel_num();
  const Eigen::Affine3f& w2c = camera.w2c().cast<float>();
  const float* w2c_matrix = w2c.data();

  // @Natalie-Beckwith 2026: Multiplying all dimension to get the total number of voxels in the 3D grid
  int total_num_voxel = voxel_num.x() *voxel_num.y() * voxel_num.z();

  int update_outside = (int) option_.update_option.update_outside;
  bool use_truncation = (bool) option_.update_option.use_truncation;
  int voxel_update = (int) option_.update_option.voxel_update;
  int sdf_interp = (int) option_.update_option.sdf_interp ;

  #ifdef GPU
  // Choose which GPU to run on, change this on a multi-GPU system.
    cudaError_t cudaStatus;
    cudaStatus = cudaSetDevice(0);
    if (cudaStatus != cudaSuccess)
    {
        fprintf(stderr, "cudaSetDevice failed!  Do you have a CUDA-capable GPU installed?\n");
        exit(1);
    }

    // code taken from: https://developer.nvidia.com/blog/how-implement-performance-metrics-cuda-cc/#timing_using_cuda_events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(taskStart);

    int numThreads = (total_num_voxel);
    int maxThreads = 1024; // max threads of system

    if (numThreads > maxThreads)
    {
      // 1024 = max number of threads per block
      numThreads = maxThreads;
    }
    // TODO: double check, may need to round up to next multiple of 1024
    // 10 items in each group, currently have 11 items, I would need 2 groups
    // add (amount that fits - 1), so 10-1=9, so I have to add 9 to 11 = 20
    // wheni divide 20/10 = 2, which is the number of groups I need
    int numBocks = (total_num_voxel + (numThreads - 1)) / numThreads;
    printf("num blocks %d:\nnum threads: %d\nnum elements: %d\n", numBocks, numThreads, total_num_voxel);

    int* d_v_outside;
    float* d_v_pos_x;
    float* d_v_pos_y;
    float* d_v_pos_z;
    float* d_v_sdf;
    int* d_v_update_num;
    float* d_cam_focal_length;
    float* d_cam_principal_point;
    float* d_img_sdf;

    // @Natalie-Beckwith 2026: Allocate GPU memory for three vectors (two input, one output)    .
    cudaMalloc((void **)&d_v_outside, total_num_voxel * sizeof(int));
    cudaMalloc((void **)&d_v_pos_x, total_num_voxel * sizeof(float));
    cudaMalloc((void **)&d_v_pos_y, total_num_voxel * sizeof(float));
    cudaMalloc((void **)&d_v_pos_z, total_num_voxel * sizeof(float));
    cudaMalloc((void **)&d_v_sdf, total_num_voxel * sizeof(float));
    cudaMalloc((void **)&d_cam_focal_length, 2 * sizeof(float));
    cudaMalloc((void **)&d_cam_principal_point, 2 * sizeof(float));
    // @Natalie-Beckwith 2026: Do later bc we don't know the size
    //cudaMalloc((void **)&d_img_sdf, );

    cudaMemcpy(d_v_outside, _v_outside, total_num_voxel * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_pos_x, _v_pos_x, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_pos_y, _v_pos_y, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_pos_z, _v_pos_z, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_sdf, _v_sdf, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_update_num, _v_update_num, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cam_focal_length, camera.cam_focal_length, 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cam_principal_point, camera.cam_principal_point, 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_img_sdf, sdf.data(), (sdf.width() * sdf.height()) * sizeof(float), cudaMemcpyHostToDevice);

    // .data() --> mem copy from pixels to device pixels
    carveGPU<<< numBocks, numThreads>>>(total_num_voxel, _v_outside.data(), _v_pos_x.data(),
                 _v_pos_y.data(), _v_pos_z.data(), _v_sdf.data(), _v_update_num.data(),
                 option_.update_option.voxel_max_update_num, 
                camera.cam_focal_length.data(), camera.cam_principal_point.data(),
                update_outside,
                use_truncation,
                voxel_update,
                roi_max.x(), roi_max.y(),
                roi_min.x(), roi_min.y(),
                max_sdf, sdf_interp, 
                sdf.width(), sdf.height(), sdf.data().data(),
                w2c_matrix);

    cudaMemcpy(_v_outside, d_v_outside, total_num_voxel * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(_v_pos_x, d_v_pos_x, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(_v_pos_y, d_v_pos_y, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(_v_pos_z, d_v_pos_z, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(_v_sdf, d_v_sdf, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(_v_update_num, d_v_update_num, total_num_voxel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(_cam_focal_length, d_cam_focal_length, 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(_cam_principal_point, d_cam_principal_point, 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(_img_sdf, d_img_sdf, (sdf.width() * sdf.height()) * sizeof(float), cudaMemcpyHostToDevice);
    
    cudaEventRecord(taskStop);

      float milliseconds = 0;
     float milliseconds2 = 0;
     cudaEventElapsedTime(&milliseconds, start, stop);
     cudaEventElapsedTime(&milliseconds2, taskStart, taskStop);
     printf("Time to run kernal: %f ms\n", milliseconds);
     printf("Time to run task: %f ms\n", milliseconds2);

    #else

  CarveCUDAInner(total_num_voxel, _v_outside.data(), _v_pos_x.data(),
                 _v_pos_y.data(), _v_pos_z.data(), _v_sdf.data(), _v_update_num.data(),
                 option_.update_option.voxel_max_update_num, 
                camera.cam_focal_length.data(), camera.cam_principal_point.data(),
                update_outside,
                use_truncation,
                voxel_update,
                roi_max.x(), roi_max.y(),
                roi_min.x(), roi_min.y(),
                max_sdf, sdf_interp, 
                sdf.width(), sdf.height(), sdf.data().data(),
                w2c_matrix);
    #endif

  timer.End();
  LOGI("CarveCUDAInner::Carve main loop %02f\n", timer.elapsed_msec());

  return true;
}

bool VoxelCarver::Carve(const Camera& camera, const Image1b& silhouette) {
  Image1f sdf(camera.width(), camera.height());
  return Carve(camera, silhouette, &sdf);
}

bool VoxelCarver::Carve(const Camera& camera, const Image1b& silhouette,
                        Image1f* sdf) {
  Eigen::Vector2i roi_min{0, 0};
  Eigen::Vector2i roi_max{silhouette.width() - 1, silhouette.height() - 1};
  return Carve(camera, silhouette, roi_min, roi_max, sdf);
}

bool VoxelCarver::Carve(const Camera& camera, const Image1f& sdf) {
  Eigen::Vector2i roi_min{0, 0};
  Eigen::Vector2i roi_max{sdf.width() - 1, sdf.height() - 1};
  return Carve(camera, roi_min, roi_max, sdf);
}

bool VoxelCarver::Carve(const std::vector<Camera>& cameras,
                        const std::vector<Image1b>& silhouettes) {
  assert(cameras.size() == silhouettes.size());

  for (size_t i = 0; i < cameras.size(); i++) {
    bool ret = Carve(cameras[i], silhouettes[i]);
    if (!ret) {
      return false;
    }
  }

  return true;
}

void VoxelCarver::ExtractVoxel(Mesh* mesh, bool inside_empty) {
  Timer<> timer;
  timer.Start();

  vacancy::ExtractVoxel(voxel_grid_.get(), mesh, inside_empty);

  timer.End();
  LOGI("VoxelCarver::ExtractVoxel %02f\n", timer.elapsed_msec());
}

void VoxelCarver::ExtractIsoSurface(Mesh* mesh, double iso_level,
                                    bool linear_interp) {
  MarchingCubes(*voxel_grid_, mesh, iso_level, linear_interp);
}

}  // namespace vacancy
