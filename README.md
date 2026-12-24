# SFND 3D Object Tracking

## Final Project Writeup

This writeup documents the implementation and validation of the 3D Object Tracking final project.

### FP.1 - Match 3D Objects

`matchBoundingBoxes()` is implemented in [src/camFusion_Student.cpp](src/camFusion_Student.cpp).
It counts keypoint correspondences for every previous/current bounding-box pair and stores the
current box with the largest count for each previous box in `bbBestMatches`.

Matches are only counted when the previous keypoint is inside a previous ROI and the corresponding
current keypoint is inside a current ROI. Invalid keypoint indices and non-finite coordinates are ignored.

### FP.2 - Lidar TTC

`computeTTCLidar()` is implemented in [src/camFusion_Student.cpp](src/camFusion_Student.cpp).
It uses the forward distance `x` of valid Lidar points, calculates median and median absolute deviation
(MAD) independently for both frames, and removes points outside
`median +/- 2.5 * 1.4826 * MAD`. The TTC is then calculated from the robust median distances:

`TTC = d_curr / (d_prev - d_curr) * delta_t`

This estimator is the median-forward-distance version of the standard TTC formula and is robust against
isolated points that are much closer or farther than the vehicle surface.

### FP.3 - Associate Keypoint Matches

`clusterKptMatchesWithROI()` is implemented in [src/camFusion_Student.cpp](src/camFusion_Student.cpp).
For each match, it verifies that the current keypoint is inside the requested bounding box and stores
the match in `BoundingBox::kptMatches`.

Euclidean motion distances between matched keypoints are filtered with the same median/MAD
approach used elsewhere. This removes implausible motion outliers before camera TTC estimation.

### FP.4 - Camera TTC

`computeTTCCamera()` is implemented in [src/camFusion_Student.cpp](src/camFusion_Student.cpp).
It compares pairwise feature distances in the previous and current frames, computes
`distance_prev / distance_curr`, and filters the ratios with median/MAD. The robust ratio is used in:

`TTC = -delta_t / (1 - robust_ratio)`

Ratios at or near 1 produce no TTC because they indicate no measurable scale change.

### FP.5 - Lidar Performance Evaluation

The project contains 78 KITTI camera and Velodyne frames and the TTC pipeline reports 10 Hz data.
The intended evaluation method is to compare each top-view Lidar cluster from
`show3DObjects()` with the preceding vehicle's rear edge and identify frames where the median distance
changes abruptly or where the TTC contradicts the observed approach rate.

The implementation supports this by:

* cropping ego-lane Lidar points;
* associating projected points to a uniquely enclosed bounding box;
* removing median/MAD outliers;
* writing camera and Lidar TTC values frame-by-frame to `ttc_results.csv`.

The runtime uses the downloaded YOLOv3-tiny weights at
`dat/yolo/yolov3-tiny.weights`. Top-view images for frames 3, 4, 12, 13, and 14 are in
`topviews/`, and the complete measured baseline is in `ttc_results.csv`.

![Frame 3 top view](topviews/lidar_frame_0003.png)
![Frame 4 top view](topviews/lidar_frame_0004.png)
![Frame 12 top view](topviews/lidar_frame_0012.png)
![Frame 13 top view](topviews/lidar_frame_0013.png)
![Frame 14 top view](topviews/lidar_frame_0014.png)

The distance scale is 100 pixels per meter. I read the nearest rear-surface cluster as approximately
7.79 m at frame 3, 7.68 m at frame 4, 7.27 m at frame 12, 7.20 m at frame 13, and 7.13 m at frame 14.
Applying `TTC = d_curr / (d_prev - d_curr) * 0.1 s` gives:

| Pair | Top-view distances | Hand TTC | Code TTC | Observation |
|---|---:|---:|---:|---|
| 3 -> 4 | 7.79 m -> 7.68 m | 6.98 s | 16.69 s | Frame 4 is too large relative to the small 0.11 m decrease. |
| 12 -> 13 | 7.27 m -> 7.20 m | 10.29 s | 14.16 s | The code predicts 3.87 s less urgently than the top view. |
| 13 -> 14 | 7.20 m -> 7.13 m | 10.19 s | 7.54 s | The code predicts 2.65 s more urgently than the top view. |

The differences come from using robust median distances for only the projected points in each clustered
ROI instead of hand-reading the same nearest rear-surface point. The median may select a different
part of the bumper, a bumper/vehicle edge, or a cluster shape that changes between frames. The
constant-velocity TTC model also assumes that closing speed is unchanged over the pair. The KITTI
sequence slows and changes speed, so the measured 0.1 s distance differences should not be expected
to remain exactly constant. This makes both abrupt TTC jumps and differences from the hand estimate
plausible.

### FP.6 - Detector / Descriptor Performance

The executable supports combinations of:

* Detectors: SHITOMASI, HARRIS, FAST, BRISK, ORB, AKAZE, SIFT
* Descriptors: BRISK, BRIEF, ORB, FREAK, AKAZE, SIFT

OpenCV was built with `opencv_contrib` and `xfeatures2d`, so BRIEF and FREAK now execute through
`cv::xfeatures2d::BriefDescriptorExtractor` and `cv::xfeatures2d::FREAK`. Supported combinations use
BF matching with Hamming or L2 norms, and KNN matching uses a 0.8 Lowe ratio threshold.

Detector and descriptor are configured near the top of [src/FinalProject_Camera.cpp](src/FinalProject_Camera.cpp).
All 35 valid combinations were run frame-by-frame with SEL_KNN and BF matching. Results are in
`ttc_results.csv`; ranking metrics are in `ttc_combination_summary.csv`.

![Frame-by-frame TTC comparison](ttc_comparison.png)

The lowest MAE against Lidar belongs to SIFT/BRIEF (1.636 s), followed by SIFT/SIFT (1.698 s),
SIFT/BRISK (1.724 s), AKAZE/BRISK (1.729 s), and AKAZE/FREAK (1.735 s). SIFT and AKAZE
combinations were generally more stable. HARRIS ranges from 2 to 4 camera-TTC NaNs across its
five descriptor combinations, and ORB combinations had larger jumps and higher distance from Lidar.

Examples of camera TTC failures:

* HARRIS/SIFT at frame 11: camera TTC 59.808 s versus Lidar 12.805 s, a 47.002 s difference.
* ORB/ORB at frame 10: camera 56.183 s versus Lidar 11.089 s, a 45.094 s difference and likely
  caused by unstable or low-quality ORB keypoint geometry inside the ROI.
* ORB/BRISK at frame 10: camera 38.477 s versus Lidar 11.089 s, a 27.388 s difference.
* ORB/ORB at frame 8: camera 4.906 s versus Lidar 13.468 s, an 8.563 s difference.

These failures are consistent with unstable keypoint localization, descriptor mismatches, too few
matched pairs, or a few incorrect pairwise distance ratios surviving the median/MAD filtering.
HARRIS now uses response-ranked candidates capped at 5000, followed by rectangle-based non-maximum
suppression, reducing nan frames to 2-4 rather than the original 6-9.

The 35-run matrix excludes only AKAZE descriptors with non-AKAZE detectors and SIFT detector with
ORB descriptor. ORB detector with SIFT descriptor is included.

Welcome to the final project of the camera course. By completing all the lessons, you now have a solid understanding of keypoint detectors, descriptors, and methods to match them between successive images. Also, you know how to detect objects in an image using the YOLO deep-learning framework. And finally, you know how to associate regions in a camera image with Lidar points in 3D space. Let's take a look at our program schematic to see what we already have accomplished and what's still missing.

<img src="images/course_code_structure.png" width="779" height="414" />

In this final project, you will implement the missing parts in the schematic. To do this, you will complete four major tasks: 
1. First, you will develop a way to match 3D objects over time by using keypoint correspondences. 
2. Second, you will compute the TTC based on Lidar measurements. 
3. You will then proceed to do the same using the camera, which requires to first associate keypoint matches to regions of interest and then to compute the TTC based on those matches. 
4. And lastly, you will conduct various tests with the framework. Your goal is to identify the most suitable detector/descriptor combination for TTC estimation and also to search for problems that can lead to faulty measurements by the camera or Lidar sensor. In the last course of this Nanodegree, you will learn about the Kalman filter, which is a great way to combine the two independent TTC measurements into an improved version which is much more reliable than a single sensor alone can be. But before we think about such things, let us focus on your final project in the camera course. 

## Dependencies for Running Locally
* cmake >= 2.8
  * All OSes: [click here for installation instructions](https://cmake.org/install/)
* make >= 4.1 (Linux, Mac), 3.81 (Windows)
  * Linux: make is installed by default on most Linux distros
  * Mac: [install Xcode command line tools to get make](https://developer.apple.com/xcode/features/)
  * Windows: [Click here for installation instructions](http://gnuwin32.sourceforge.net/packages/make.htm)
* Git LFS
  * Weight files are handled using [LFS](https://git-lfs.github.com/)
  * Install Git LFS before cloning this Repo.
* OpenCV >= 4.1
  * This must be compiled from source using the `-D OPENCV_ENABLE_NONFREE=ON` cmake flag for testing the SIFT and SURF detectors.
  * The OpenCV 4.1.0 source code can be found [here](https://github.com/opencv/opencv/tree/4.1.0)
* gcc/g++ >= 5.4
  * Linux: gcc / g++ is installed by default on most Linux distros
  * Mac: same deal as make - [install Xcode command line tools](https://developer.apple.com/xcode/features/)
  * Windows: recommend using [MinGW](http://www.mingw.org/)

## Basic Build Instructions

1. Clone this repo.
2. Make a build directory in the top level project directory: `mkdir build && cd build`
3. Compile: `cmake .. && make`
4. Run it: `./3D_object_tracking`.

## YOLO Weights

The repository includes Git LFS pointers for the YOLO weights. If the `.weights` files contain only
pointer text, download the tiny model directly:

```bash
curl -L --fail --retry 3 -o dat/yolo/yolov3-tiny.weights \
  https://pjreddie.com/media/files/yolov3-tiny.weights
```
