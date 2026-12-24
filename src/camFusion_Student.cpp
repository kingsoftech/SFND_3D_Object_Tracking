
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "camFusion.hpp"
#include "dataStructures.h"

using namespace std;

namespace
{
double medianOf(vector<double> values)
{
    if (values.empty())
    {
        return numeric_limits<double>::quiet_NaN();
    }

    size_t middle = values.size() / 2;
    nth_element(values.begin(), values.begin() + middle, values.end());
    double median = values[middle];

    if (values.size() % 2 == 0)
    {
        nth_element(values.begin(), values.begin() + middle - 1, values.end());
        median = (median + values[middle - 1]) * 0.5;
    }

    return median;
}

double medianAbsoluteDeviation(const vector<double>& values, double median)
{
    vector<double> deviations;
    deviations.reserve(values.size());
    for (double value : values)
    {
        deviations.push_back(abs(value - median));
    }
    return medianOf(deviations);
}

bool hasUsableCoordinates(const cv::KeyPoint& keypoint)
{
    return isfinite(keypoint.pt.x) && isfinite(keypoint.pt.y);
}
}


// Create groups of Lidar points whose projection into the camera falls into the same bounding box
void clusterLidarWithROI(std::vector<BoundingBox> &boundingBoxes, std::vector<LidarPoint> &lidarPoints, float shrinkFactor, cv::Mat &P_rect_xx, cv::Mat &R_rect_xx, cv::Mat &RT)
{
    // loop over all Lidar points and associate them to a 2D bounding box
    cv::Mat X(4, 1, cv::DataType<double>::type);
    cv::Mat Y(3, 1, cv::DataType<double>::type);

    for (auto it1 = lidarPoints.begin(); it1 != lidarPoints.end(); ++it1)
    {
        // assemble vector for matrix-vector-multiplication
        X.at<double>(0, 0) = it1->x;
        X.at<double>(1, 0) = it1->y;
        X.at<double>(2, 0) = it1->z;
        X.at<double>(3, 0) = 1;

        // project Lidar point into camera
        Y = P_rect_xx * R_rect_xx * RT * X;
        cv::Point pt;
        // pixel coordinates
        pt.x = Y.at<double>(0, 0) / Y.at<double>(2, 0); 
        pt.y = Y.at<double>(1, 0) / Y.at<double>(2, 0); 

        vector<vector<BoundingBox>::iterator> enclosingBoxes; // pointers to all bounding boxes which enclose the current Lidar point
        for (vector<BoundingBox>::iterator it2 = boundingBoxes.begin(); it2 != boundingBoxes.end(); ++it2)
        {
            // shrink current bounding box slightly to avoid having too many outlier points around the edges
            cv::Rect smallerBox;
            smallerBox.x = (*it2).roi.x + shrinkFactor * (*it2).roi.width / 2.0;
            smallerBox.y = (*it2).roi.y + shrinkFactor * (*it2).roi.height / 2.0;
            smallerBox.width = (*it2).roi.width * (1 - shrinkFactor);
            smallerBox.height = (*it2).roi.height * (1 - shrinkFactor);

            // check wether point is within current bounding box
            if (smallerBox.contains(pt))
            {
                enclosingBoxes.push_back(it2);
            }

        } // eof loop over all bounding boxes

        // check wether point has been enclosed by one or by multiple boxes
        if (enclosingBoxes.size() == 1)
        { 
            // add Lidar point to bounding box
            enclosingBoxes[0]->lidarPoints.push_back(*it1);
        }

    } // eof loop over all Lidar points
}

/* 
* The show3DObjects() function below can handle different output image sizes, but the text output has been manually tuned to fit the 2000x2000 size. 
* However, you can make this function work for other sizes too.
* For instance, to use a 1000x1000 size, adjusting the text positions by dividing them by 2.
*/
void show3DObjects(std::vector<BoundingBox> &boundingBoxes, cv::Size worldSize, cv::Size imageSize, bool bWait,
                   const std::string &outputPath)
{
    // create topview image
    cv::Mat topviewImg(imageSize, CV_8UC3, cv::Scalar(255, 255, 255));

    for(auto it1=boundingBoxes.begin(); it1!=boundingBoxes.end(); ++it1)
    {
        // create randomized color for current 3D object
        cv::RNG rng(it1->boxID);
        cv::Scalar currColor = cv::Scalar(rng.uniform(0,150), rng.uniform(0, 150), rng.uniform(0, 150));

        // plot Lidar points into top view image
        int top=1e8, left=1e8, bottom=0.0, right=0.0; 
        float xwmin=1e8, ywmin=1e8, ywmax=-1e8;
        for (auto it2 = it1->lidarPoints.begin(); it2 != it1->lidarPoints.end(); ++it2)
        {
            // world coordinates
            float xw = (*it2).x; // world position in m with x facing forward from sensor
            float yw = (*it2).y; // world position in m with y facing left from sensor
            xwmin = xwmin<xw ? xwmin : xw;
            ywmin = ywmin<yw ? ywmin : yw;
            ywmax = ywmax>yw ? ywmax : yw;

            // top-view coordinates
            int y = (-xw * imageSize.height / worldSize.height) + imageSize.height;
            int x = (-yw * imageSize.width / worldSize.width) + imageSize.width / 2;

            // find enclosing rectangle
            top = top<y ? top : y;
            left = left<x ? left : x;
            bottom = bottom>y ? bottom : y;
            right = right>x ? right : x;

            // draw individual point
            cv::circle(topviewImg, cv::Point(x, y), 4, currColor, -1);
        }

        // draw enclosing rectangle
        cv::rectangle(topviewImg, cv::Point(left, top), cv::Point(right, bottom),cv::Scalar(0,0,0), 2);

        // augment object with some key data
        char str1[200], str2[200];
        sprintf(str1, "id=%d, #pts=%d", it1->boxID, (int)it1->lidarPoints.size());
        putText(topviewImg, str1, cv::Point2f(left-250, bottom+50), cv::FONT_ITALIC, 2, currColor);
        sprintf(str2, "xmin=%2.2f m, yw=%2.2f m", xwmin, ywmax-ywmin);
        putText(topviewImg, str2, cv::Point2f(left-250, bottom+125), cv::FONT_ITALIC, 2, currColor);  
    }

    // plot distance markers
    float lineSpacing = 2.0; // gap between distance markers
    int nMarkers = floor(worldSize.height / lineSpacing);
    for (size_t i = 0; i < nMarkers; ++i)
    {
        int y = (-(i * lineSpacing) * imageSize.height / worldSize.height) + imageSize.height;
        cv::line(topviewImg, cv::Point(0, y), cv::Point(imageSize.width, y), cv::Scalar(255, 0, 0));
    }

    // display image
    if (!outputPath.empty())
    {
        cv::imwrite(outputPath, topviewImg);
    }

    string windowName = "3D Objects";
    cv::namedWindow(windowName, 1);
    cv::imshow(windowName, topviewImg);

    if(bWait)
    {
        cv::waitKey(0); // wait for key to be pressed
    }
}


// associate a given bounding box with the keypoints it contains
void clusterKptMatchesWithROI(BoundingBox &boundingBox, std::vector<cv::KeyPoint> &kptsPrev, std::vector<cv::KeyPoint> &kptsCurr, std::vector<cv::DMatch> &kptMatches)
{
    boundingBox.kptMatches.clear();

    vector<pair<cv::DMatch, double>> candidates;
    vector<double> distances;

    for (const cv::DMatch& match : kptMatches)
    {
        if (match.queryIdx < 0 || match.trainIdx < 0 ||
            match.queryIdx >= static_cast<int>(kptsPrev.size()) ||
            match.trainIdx >= static_cast<int>(kptsCurr.size()))
        {
            continue;
        }

        const cv::KeyPoint& prev = kptsPrev[match.queryIdx];
        const cv::KeyPoint& curr = kptsCurr[match.trainIdx];
        if (!hasUsableCoordinates(prev) || !hasUsableCoordinates(curr) ||
            !boundingBox.roi.contains(curr.pt))
        {
            continue;
        }

        double distance = cv::norm(prev.pt - curr.pt);
        if (isfinite(distance) && distance > 0.0)
        {
            candidates.push_back({match, distance});
            distances.push_back(distance);
        }
    }

    if (candidates.empty())
    {
        return;
    }

    double medianDistance = medianOf(distances);
    double mad = medianAbsoluteDeviation(distances, medianDistance);

    double distanceLimit;
    if (isfinite(mad) && mad > numeric_limits<double>::epsilon())
    {
        distanceLimit = medianDistance + 2.5 * 1.4826 * mad;
    }
    else
    {
        distanceLimit = max(medianDistance * 1.5, medianDistance + 0.5);
    }

    for (const auto& candidate : candidates)
    {
        if (candidate.second <= distanceLimit)
        {
            boundingBox.kptMatches.push_back(candidate.first);
        }
    }
}


// Compute time-to-collision (TTC) based on keypoint correspondences in successive images
void computeTTCCamera(std::vector<cv::KeyPoint> &kptsPrev, std::vector<cv::KeyPoint> &kptsCurr, 
                      std::vector<cv::DMatch> kptMatches, double frameRate, double &TTC, cv::Mat *visImg)
{
    TTC = numeric_limits<double>::quiet_NaN();
    if (frameRate <= 0.0 || kptMatches.size() < 2)
    {
        return;
    }

    vector<double> ratios;
    // Compare distances between every pair of keypoint correspondences.
    // Their current/previous ratio is invariant to camera translation and
    // indicates the scale change of the moving object.
    for (size_t i = 0; i + 1 < kptMatches.size(); ++i)
    {
        for (size_t j = i + 1; j < kptMatches.size(); ++j)
        {
            const cv::DMatch& first = kptMatches[i];
            const cv::DMatch& second = kptMatches[j];
            if (first.queryIdx < 0 || first.trainIdx < 0 ||
                second.queryIdx < 0 || second.trainIdx < 0 ||
                first.queryIdx >= static_cast<int>(kptsPrev.size()) ||
                first.trainIdx >= static_cast<int>(kptsCurr.size()) ||
                second.queryIdx >= static_cast<int>(kptsPrev.size()) ||
                second.trainIdx >= static_cast<int>(kptsCurr.size()))
            {
                continue;
            }

            double prevDistance = cv::norm(kptsPrev[first.queryIdx].pt -
                                           kptsPrev[second.queryIdx].pt);
            double currDistance = cv::norm(kptsCurr[first.trainIdx].pt -
                                           kptsCurr[second.trainIdx].pt);
            if (isfinite(prevDistance) && isfinite(currDistance) &&
                prevDistance > numeric_limits<double>::epsilon() &&
                currDistance > numeric_limits<double>::epsilon())
            {
                ratios.push_back(currDistance / prevDistance);
            }
        }
    }

    if (ratios.empty())
    {
        return;
    }

    double medianRatio = medianOf(ratios);
    double mad = medianAbsoluteDeviation(ratios, medianRatio);
    vector<double> inliers;
    for (double ratio : ratios)
    {
        if (!isfinite(ratio))
        {
            continue;
        }
        if (mad > numeric_limits<double>::epsilon())
        {
            if (abs(ratio - medianRatio) <= 2.5 * 1.4826 * mad)
            {
                inliers.push_back(ratio);
            }
        }
        else
        {
            inliers.push_back(ratio);
        }
    }
    if (inliers.empty())
    {
        return;
    }

    double robustRatio = medianOf(inliers);
    if (!isfinite(robustRatio) || abs(1.0 - robustRatio) <= numeric_limits<double>::epsilon())
    {
        return;
    }

    double deltaT = 1.0 / frameRate;
    double ttc = -deltaT / (1.0 - robustRatio);
    if (isfinite(ttc) && ttc > 0.0)
    {
        TTC = ttc;
    }
}


void computeTTCLidar(std::vector<LidarPoint> &lidarPointsPrev,
                     std::vector<LidarPoint> &lidarPointsCurr, double frameRate, double &TTC)
{
    TTC = numeric_limits<double>::quiet_NaN();
    if (frameRate <= 0.0)
    {
        return;
    }

    auto robustDistances = [](const vector<LidarPoint>& points) {
        vector<double> distances;
        distances.reserve(points.size());
        for (const LidarPoint& point : points)
        {
            if (isfinite(point.x) && isfinite(point.y) && isfinite(point.z) &&
                point.x > 0.0)
            {
                distances.push_back(point.x);
            }
        }
        if (distances.empty())
        {
            return numeric_limits<double>::quiet_NaN();
        }

        double median = medianOf(distances);
        double mad = medianAbsoluteDeviation(distances, median);
        vector<double> inliers;
        for (double distance : distances)
        {
            if (isfinite(mad) && mad > numeric_limits<double>::epsilon())
            {
                if (abs(distance - median) <= 2.5 * 1.4826 * mad)
                {
                    inliers.push_back(distance);
                }
            }
            else
            {
                inliers.push_back(distance);
            }
        }
        return medianOf(inliers);
    };

    double distancePrev = robustDistances(lidarPointsPrev);
    double distanceCurr = robustDistances(lidarPointsCurr);
    if (!isfinite(distancePrev) || !isfinite(distanceCurr) ||
        distancePrev <= numeric_limits<double>::epsilon())
    {
        return;
    }

    double deltaDistance = distanceCurr - distancePrev;
    if (abs(deltaDistance) <= numeric_limits<double>::epsilon())
    {
        return;
    }

    double ttc = distanceCurr / -deltaDistance * (1.0 / frameRate);
    if (isfinite(ttc) && ttc > 0.0)
    {
        TTC = ttc;
    }
}


void matchBoundingBoxes(std::vector<cv::DMatch> &matches, std::map<int, int> &bbBestMatches, DataFrame &prevFrame, DataFrame &currFrame)
{
    bbBestMatches.clear();

    // Votes[previous box ID][current box ID] counts correspondences whose
    // previous and current keypoints fall in the respective ROIs.
    map<int, map<int, int>> votes;

    for (const cv::DMatch& match : matches)
    {
        if (match.queryIdx < 0 || match.trainIdx < 0 ||
            match.queryIdx >= static_cast<int>(prevFrame.keypoints.size()) ||
            match.trainIdx >= static_cast<int>(currFrame.keypoints.size()))
        {
            continue;
        }

        const cv::Point2f& prevPoint = prevFrame.keypoints[match.queryIdx].pt;
        const cv::Point2f& currPoint = currFrame.keypoints[match.trainIdx].pt;
        if (!isfinite(prevPoint.x) || !isfinite(prevPoint.y) ||
            !isfinite(currPoint.x) || !isfinite(currPoint.y))
        {
            continue;
        }

        for (const BoundingBox& prevBox : prevFrame.boundingBoxes)
        {
            if (!prevBox.roi.contains(prevPoint))
            {
                continue;
            }

            for (const BoundingBox& currBox : currFrame.boundingBoxes)
            {
                if (currBox.roi.contains(currPoint))
                {
                    ++votes[prevBox.boxID][currBox.boxID];
                }
            }
        }
    }

    for (const auto& prevEntry : votes)
    {
        int bestCurrentBox = -1;
        int highestCount = 0;
        for (const auto& currEntry : prevEntry.second)
        {
            if (currEntry.second > highestCount)
            {
                highestCount = currEntry.second;
                bestCurrentBox = currEntry.first;
            }
        }
        if (highestCount > 0)
        {
            bbBestMatches[prevEntry.first] = bestCurrentBox;
        }
    }
}
