# Project Proposal

## What are we building?
* We will be implementing the Voxel Carving algorithm.

### What is it?
* Voxel Carving creates a 3D model from several 2D images from different angles.
* It starts with a 3D solid block of 3D pixels, also known as voxels. Gradually, the voxels that do not match the 2D images are cut away. Finally, you are left with a 3D image.

![example](https://www.researchgate.net/profile/Edmond-Boyer/publication/221506103/figure/fig7/AS:668741696225293@1536451853480/Principle-of-voxel-carving.png)

### Marching cubes algorithm
https://graphics.stanford.edu/~mdfisher/MarchingCubes.html


## How will the algorithm work?
* CUDA does not have a built in algorthim. So, we will have to implement this ourselves.


## Attribution and Changes
* The CPU implementation of this project is a fork of [vacancy](https://github.com/unclearness/vacancy) by @[unclearness](https://github.com) and @[decrispell](https://github.com/decrispell).

## Our Modifications
* Altered build files so the CPU implementation runs on a Mac.
* Implemented GPU with CUDA.
### Files
* 

---

* created git repo: https://github.com/Natalie-Beckwith/CS396-Final_Project_MexicoCity

I made a remote from my git project to the github repo: `git remote add github https://github.com/Natalie-Beckwith/CS396-Final_Project_MexicoCity.git` and `git push -u github master`

Entered these commands onto Google Code Collab:
commands from:
* https://git-scm.com/book/en/v2/Git-Tools-Submodules
* https://www.geeksforgeeks.org/installation-guide/how-to-install-and-use-git-in-google-colab/

```
!git clone -b master https://github.com/Natalie-Beckwith/CS396-Final_Project_MexicoCity.git github
```

```
%cd github
!git submodule update --init --recursive
```
output:
```
Cloning into 'github'...
remote: Enumerating objects: 382, done.
remote: Counting objects: 100% (382/382), done.
remote: Compressing objects: 100% (115/115), done.
remote: Total 382 (delta 204), reused 382 (delta 204), pack-reused 0 (from 0)
Receiving objects: 100% (382/382), 435.49 KiB | 13.20 MiB/s, done.
Resolving deltas: 100% (204/204), done.
```
```
!cmake -S . -B build -DVACANCY_USE_OPENMP=OFF 
!cmake --build build
```
```
%cd bin
!./vacancy_examples
```

### CPU OUTPUT:
```
/content/github/bin
VoxelCarver::Carve make SDF 3.580000
VoxelCarver::Carve main loop 4.685000
VoxelCarver::ExtractVoxel 86.127000
MarchingCubes 11.584000
MarchingCubes 11.229000
desired channel 1, actual 393480160
VoxelCarver::Carve make SDF 0.001000
VoxelCarver::Carve main loop 1.278000
image is empty
VoxelCarver::ExtractVoxel 63.751000
MarchingCubes 11.573000
MarchingCubes 11.300000
desired channel 1, actual 393396304
VoxelCarver::Carve make SDF 0.002000
VoxelCarver::Carve main loop 1.336000
image is empty
VoxelCarver::ExtractVoxel 78.083000
MarchingCubes 16.813000
MarchingCubes 17.242000
desired channel 1, actual 393396304
VoxelCarver::Carve make SDF 0.001000
VoxelCarver::Carve main loop 2.113000
image is empty
VoxelCarver::ExtractVoxel 110.459000
MarchingCubes 11.554000
MarchingCubes 15.329000
desired channel 1, actual 393396304
VoxelCarver::Carve make SDF 0.001000
VoxelCarver::Carve main loop 1.369000
image is empty
VoxelCarver::ExtractVoxel 77.103000
MarchingCubes 11.355000
MarchingCubes 11.233000
desired channel 1, actual 393396304
VoxelCarver::Carve make SDF 0.001000
VoxelCarver::Carve main loop 1.415000
image is empty
VoxelCarver::ExtractVoxel 75.790000
MarchingCubes 12.277000
MarchingCubes 11.813000
```