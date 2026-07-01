Industrial Object Detection & Counting (Classical Computer Vision)
This project implements an automatic industrial object detection and counting system using pure classical image‑processing algorithms (no machine learning models involved).
The goal is to analyze an image from a production line (or any similar scene containing objects such as coins, bolts, or fruits) and extract detailed information about each item.

🔧 Techniques Used
The solution is built using standard computer‑vision methods, including:

Connected Components Analysis

Contour Detection & Shape Analysis

Morphological Operations

Thresholding & Otsu Binarization

These methods are combined to segment objects, measure their properties, and classify them based on size.

🎯 Output Features
The program produces:

A processed image containing:

Colored bounding boxes around each detected object

Object index numbers drawn on the image

A statistics panel showing:

Total number of objects

Number of normal objects

Number of defective objects (too small or too large compared to the average)

A CSV file containing detailed information for each object:

Object ID

Area (in pixels)

Position

Status (normal / defective)

📝 Purpose
This exercise demonstrates how classical computer‑vision techniques can be used to build a complete industrial inspection pipeline without relying on deep learning models.