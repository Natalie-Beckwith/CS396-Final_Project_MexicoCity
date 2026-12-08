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

## Helpful links

https://github.com/unclearness/vacancy
https://github.com/caomw/Visual-Hull/blob/master/matlab/visual_hull_test.cu
