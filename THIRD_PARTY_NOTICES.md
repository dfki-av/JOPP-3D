# Third-party notices

JOPP-3D includes or adapts code and data from the projects below. Each keeps its
original license, and the copyright notices are reproduced here as those licenses
require. Entries are added as the corresponding code is included in this repository.

## OpenMask3D (MIT)

The semantic alignment in `jopp3d/alignment/` (visibility computation, SAM prompting,
multi-level crops and CLIP embedding) is adapted from
https://github.com/OpenMask3D/openmask3d.

```
MIT License

Copyright (c) 2023 OpenMask3D

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Segment Anything 3D (MIT)

The JOPP-3D(f) proposals in `jopp3d/proposals/sam3d.py` adapt the mask lifting and
merging of https://github.com/Pointcept/SegmentAnything3D to panoramic captures.

```
MIT License

Copyright (c) 2023 Pointcept

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Mask3D (MIT)

`third_party/mask3d/` holds Mask3D (https://github.com/JonasSchult/Mask3D) as packaged
by OpenMask3D for class-agnostic masks, with the changes listed in
`third_party/mask3d/README.md`. Its license is in `third_party/mask3d/LICENSE`. Files
derived from VoteNet, 3DETR and DETR (Facebook, Inc. and its affiliates) keep their
original copyright headers.

## Mask3D predictions

The precomputed S3DIS proposals (`proposals/mask3d_release.npz`) are derived from the
S3DIS Area-5 instance predictions released by the Mask3D authors (J. Schult et al.,
"Mask3D: Mask Transformer for 3D Semantic Instance Segmentation", ICRA 2023,
https://github.com/JonasSchult/Mask3D, MIT License).
`scripts/convert_mask3d_release.py` regenerates them from that release.

## Spherical-Package (BSD 3-Clause)

`jopp3d/tangent/assets/icosphere_face_vertices.npy` and
`jopp3d/tangent/assets/icosphere_barycenters.npy` hold the regular icosahedron
(face vertices and face barycenters) exported from
https://github.com/meder411/Spherical-Package.

```
BSD 3-Clause License

Copyright (c) 2020, University of North Carolina at Chapel Hill
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
