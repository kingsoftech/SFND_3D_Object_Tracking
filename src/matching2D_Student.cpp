
#include <numeric>
#include "matching2D.hpp"
#include <opencv2/dnn.hpp>

using namespace std;

void detKeypointsHarris(vector<cv::KeyPoint>& keypoints, cv::Mat& img, bool bVis)
{
    cv::Mat dst = cv::Mat::zeros(img.size(), CV_32FC1);
    cv::cornerHarris(img, dst, 2, 3, 0.04);
    cv::normalize(dst, dst, 0, 255, cv::NORM_MINMAX);

    vector<cv::KeyPoint> candidates;
    for (int y = 0; y < dst.rows; ++y)
    {
        for (int x = 0; x < dst.cols; ++x)
        {
            if (dst.at<float>(y, x) > 25.0f)
            {
                candidates.emplace_back(cv::Point2f(static_cast<float>(x),
                                                    static_cast<float>(y)),
                                        2.0f, -1, dst.at<float>(y, x));
            }
        }
    }

    sort(candidates.begin(), candidates.end(),
         [](const cv::KeyPoint& first, const cv::KeyPoint& second) {
             return first.response > second.response;
         });
    if (candidates.size() > 5000)
    {
        candidates.resize(5000);
    }

    vector<cv::KeyPoint> suppressed = candidates;
    vector<float> responses;
    responses.reserve(suppressed.size());
    for (const cv::KeyPoint& candidate : suppressed)
    {
        responses.push_back(candidate.response);
    }

    vector<int> indices;
    vector<cv::Rect> boxes;
    boxes.reserve(suppressed.size());
    for (const cv::KeyPoint& candidate : suppressed)
    {
        int radius = 2;
        boxes.emplace_back(
            cv::Rect(static_cast<int>(candidate.pt.x) - radius,
                     static_cast<int>(candidate.pt.y) - radius,
                     2 * radius + 1,
                     2 * radius + 1));
    }
    cv::dnn::NMSBoxes(boxes, responses, 0.01f, 0.3f, indices);

    candidates.clear();
    candidates.reserve(indices.size());
    for (int index : indices)
    {
        candidates.push_back(suppressed[index]);
    }
    cv::KeyPointsFilter::retainBest(candidates, 250);
    keypoints = candidates;

    if (bVis)
    {
        cv::Mat visImage = img.clone();
        cv::drawKeypoints(img, keypoints, visImage, cv::Scalar::all(-1),
                          cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        cv::imshow("Harris Corner Detector Results", visImage);
        cv::waitKey(0);
    }
}

void detKeypointsModern(vector<cv::KeyPoint>& keypoints, cv::Mat& img,
                        string detectorType, bool bVis)
{
    cv::Ptr<cv::FeatureDetector> detector;
    if (detectorType == "FAST")
    {
        detector = cv::FastFeatureDetector::create();
    }
    else if (detectorType == "BRISK")
    {
        detector = cv::BRISK::create();
    }
    else if (detectorType == "ORB")
    {
        detector = cv::ORB::create();
    }
    else if (detectorType == "AKAZE")
    {
        detector = cv::AKAZE::create();
    }
    else if (detectorType == "SIFT")
    {
        detector = cv::SIFT::create();
    }
    else
    {
        throw runtime_error("Unsupported detector type: " + detectorType);
    }

    detector->detect(img, keypoints);

    if (bVis)
    {
        cv::Mat visImage = img.clone();
        cv::drawKeypoints(img, keypoints, visImage, cv::Scalar::all(-1),
                          cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        cv::imshow(detectorType + " Detector Results", visImage);
        cv::waitKey(0);
    }
}

// Find best matches for keypoints in two camera images based on several matching methods
void matchDescriptors(std::vector<cv::KeyPoint> &kPtsSource, std::vector<cv::KeyPoint> &kPtsRef, cv::Mat &descSource, cv::Mat &descRef,
                      std::vector<cv::DMatch> &matches, std::string descriptorType, std::string matcherType, std::string selectorType)
{
    // configure matcher
    bool crossCheck = false;
    cv::Ptr<cv::DescriptorMatcher> matcher;

    if (matcherType.compare("MAT_BF") == 0)
    {
        int normType = descSource.type() == CV_32F ? cv::NORM_L2 : cv::NORM_HAMMING;
        matcher = cv::BFMatcher::create(normType, crossCheck);
    }
    else if (matcherType.compare("MAT_FLANN") == 0)
    {
        if (descSource.type() == CV_32F)
        {
            matcher = cv::FlannBasedMatcher::create();
        }
        else
        {
            cv::Ptr<cv::flann::IndexParams> indexParams =
                cv::makePtr<cv::flann::LshIndexParams>(12, 20, 2);
            cv::Ptr<cv::flann::SearchParams> searchParams =
                cv::makePtr<cv::flann::SearchParams>(50);
            matcher = cv::makePtr<cv::FlannBasedMatcher>(indexParams, searchParams);
        }
    }

    // perform matching task
    if (selectorType.compare("SEL_NN") == 0)
    { // nearest neighbor (best match)

        matcher->match(descSource, descRef, matches); // Finds the best match for each descriptor in desc1
    }
    else if (selectorType.compare("SEL_KNN") == 0)
    { // k nearest neighbors (k=2)
        vector<vector<cv::DMatch>> knnMatches;
        matcher->knnMatch(descSource, descRef, knnMatches, 2);
        matches.clear();
        for (const auto& neighbors : knnMatches)
        {
            if (neighbors.size() == 2 &&
                neighbors[0].distance < 0.8 * neighbors[1].distance)
            {
                matches.push_back(neighbors[0]);
            }
        }
    }
}

// Use one of several types of state-of-art descriptors to uniquely identify keypoints
void descKeypoints(vector<cv::KeyPoint> &keypoints, cv::Mat &img, cv::Mat &descriptors, string descriptorType)
{
    // select appropriate descriptor
    cv::Ptr<cv::DescriptorExtractor> extractor;
    if (descriptorType.compare("BRISK") == 0)
    {

        int threshold = 30;        // FAST/AGAST detection threshold score.
        int octaves = 3;           // detection octaves (use 0 to do single scale)
        float patternScale = 1.0f; // apply this scale to the pattern used for sampling the neighbourhood of a keypoint.

        extractor = cv::BRISK::create(threshold, octaves, patternScale);
    }
    else if (descriptorType.compare("BRIEF") == 0)
    {
        extractor = cv::xfeatures2d::BriefDescriptorExtractor::create();
    }
    else if (descriptorType.compare("ORB") == 0)
    {
        extractor = cv::ORB::create();
    }
    else if (descriptorType.compare("FREAK") == 0)
    {
        extractor = cv::xfeatures2d::FREAK::create();
    }
    else if (descriptorType.compare("AKAZE") == 0)
    {
        extractor = cv::AKAZE::create();
    }
    else if (descriptorType.compare("SIFT") == 0)
    {
#if CV_VERSION_MAJOR >= 4
        extractor = cv::SIFT::create();
#else
        throw runtime_error("SIFT descriptor requires OpenCV 4");
#endif
    }
    else
    {
        throw runtime_error("Unsupported descriptor type: " + descriptorType);
    }

    // perform feature description
    double t = (double)cv::getTickCount();
    extractor->compute(img, keypoints, descriptors);
    t = ((double)cv::getTickCount() - t) / cv::getTickFrequency();
    cout << descriptorType << " descriptor extraction in " << 1000 * t / 1.0 << " ms" << endl;
}

// Detect keypoints in image using the traditional Shi-Thomasi detector
void detKeypointsShiTomasi(vector<cv::KeyPoint> &keypoints, cv::Mat &img, bool bVis)
{
    // compute detector parameters based on image size
    int blockSize = 4;       //  size of an average block for computing a derivative covariation matrix over each pixel neighborhood
    double maxOverlap = 0.0; // max. permissible overlap between two features in %
    double minDistance = (1.0 - maxOverlap) * blockSize;
    int maxCorners = img.rows * img.cols / max(1.0, minDistance); // max. num. of keypoints

    double qualityLevel = 0.01; // minimal accepted quality of image corners
    double k = 0.04;

    // Apply corner detection
    double t = (double)cv::getTickCount();
    vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(img, corners, maxCorners, qualityLevel, minDistance, cv::Mat(), blockSize, false, k);

    // add corners to result vector
    for (auto it = corners.begin(); it != corners.end(); ++it)
    {

        cv::KeyPoint newKeyPoint;
        newKeyPoint.pt = cv::Point2f((*it).x, (*it).y);
        newKeyPoint.size = blockSize;
        keypoints.push_back(newKeyPoint);
    }
    t = ((double)cv::getTickCount() - t) / cv::getTickFrequency();
    cout << "Shi-Tomasi detection with n=" << keypoints.size() << " keypoints in " << 1000 * t / 1.0 << " ms" << endl;

    // visualize results
    if (bVis)
    {
        cv::Mat visImage = img.clone();
        cv::drawKeypoints(img, keypoints, visImage, cv::Scalar::all(-1), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
        string windowName = "Shi-Tomasi Corner Detector Results";
        cv::namedWindow(windowName, 6);
        imshow(windowName, visImage);
        cv::waitKey(0);
    }
}