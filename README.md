# Project Hospital: AI-Powered Medical Image Analysis Suite

Welcome to Project Hospital, a comprehensive suite of tools designed to streamline medical imaging workflows with the power of artificial intelligence. This project provides a collection of Python scripts for processing, analyzing, and annotating medical images, with a focus on object detection and workflow automation.

## 📖 Table of Contents

- [About the Project](#about-the-project)
- [Core Features](#core-features)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
  - [Local Processing Workflow](#local-processing-workflow)
  - [DICOM Server Integration](#dicom-server-integration)
- [Future Work](#future-work)

## 🌟 About the Project

Project Hospital is a versatile and powerful toolkit for developers, researchers, and clinicians working with medical imaging data. It combines the flexibility of local script-based processing with the robustness of DICOM server integration, making it suitable for a wide range of applications, from research experiments to clinical pipelines.

The project is built using a modern stack of open-source technologies, including:

- **Python:** The primary programming language for all scripts.
- **Pydicom:** For parsing and handling DICOM files.
- **OpenCV:** For image and video processing.
- **PyTorch & YOLOv8:** For AI-powered object detection.
- **CustomTkinter:** For creating a modern, user-friendly graphical interface.
- **Orthanc:** As a potential DICOM server for clinical workflow integration.

## ✨ Core Features

This project offers a range of features to simplify and accelerate medical image analysis:

- **DICOM to BMP Conversion:** Easily convert medical DICOM files into the more common BMP format, with automatic organization of files based on patient, study, and series metadata.
- **AI-Powered Object Detection:** Utilize a pre-trained YOLOv8 model to detect objects of interest in videos and images, with customizable confidence thresholds.
- **Automated Annotation Generation:** Automatically create annotations for object detection models by processing videos and generating YOLO-formatted label files. This is a powerful tool for building custom datasets for training new AI models.
- **DICOM Server Integration:** Connect to a DICOM server (such as Orthanc) to fetch studies, series, and instances for analysis, and then send them to an AI service endpoint. This allows for seamless integration into clinical workflows.
- **Modern GUI (Under Development):** A user-friendly graphical interface built with `customtkinter` that provides a modern and intuitive way to interact with the project's features.

## 📂 Project Structure

The project is organized into a collection of scripts, each with a specific purpose. Here's a breakdown of the key files and what they do:

| File | Description |
| --- | --- |
| `01_convert_dicom_to_bmp.py` | Converts DICOM files to BMP images, organizing them into a structured directory. |
| `yolov8_detection.py` | Performs real-time object detection on video files using a pre-trained YOLOv8 model. |
| `auto_annotation_torch.py` | Automates the process of generating annotations for object detection models from a directory of videos. |
| `pipelines.py` | Integrates with a DICOM server to fetch medical images and send them to an AI service for analysis. |
| `tkinter_gui.py` | A modern GUI application (currently a work in progress) for interacting with the project's features. |
| `...` | Other utility scripts for various tasks such as image cropping, resizing, and data splitting. |

## 🚀 Getting Started

To get started with Project Hospital, you'll need to have Python and a few other dependencies installed on your system.

### Prerequisites

- Python 3.8 or higher
- `pip` (Python package installer)

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/project-hospital.git
    cd project-hospital
    ```
2.  **Install the required Python packages:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: A `requirements.txt` file is not yet included in the project, but you can install the necessary packages manually as listed below.)*
    ```bash
    pip install pydicom opencv-python ultralytics torch torchvision torchaudio customtkinter requests
    ```

## Usage

Project Hospital can be used in two main ways: for local processing of files or for integration with a DICOM server.

### Local Processing Workflow

This workflow is ideal for research, experimentation, and batch processing of files on your local machine.

1.  **Convert DICOM to BMP:**
    - Place your DICOM files in a directory.
    - Open `01_convert_dicom_to_bmp.py` and set the `dicom_data_folder` and `output_folder` variables.
    - Run the script: `python 01_convert_dicom_to_bmp.py`
2.  **Detect Objects in a Video:**
    - Open `yolov8_detection.py` and set the `VIDEO_NAME` variable to the path of your video file.
    - Run the script: `python yolov8_detection.py`
3.  **Generate Annotations:**
    - Place your videos in a directory.
    - Open `auto_annotation_torch.py` and set the `DIRECTORY_PATH` variable.
    - Run the script: `python auto_annotation_torch.py`

### DICOM Server Integration

This workflow is designed for integrating the project into a clinical environment with a DICOM server like Orthanc.

1.  **Configure the Pipeline:**
    - Open `pipelines.py`.
    - Set the `server_url` and `auth` variables to match your DICOM server's configuration.
    - Set the `ai_service_url` to the endpoint of your AI service.
2.  **Run the Pipeline:**
    - Execute the script: `python pipelines.py`
    - The script will fetch the latest study from the DICOM server, process the images, and send them to the AI service for analysis.

## 🔮 Future Work

Project Hospital is an actively developing project. Here are some of the planned improvements for the future:

- **Integrate the GUI:** Connect the `tkinter_gui.py` application to the backend scripts to provide a seamless and user-friendly experience.
- **Add a `requirements.txt` file:** To simplify the installation of dependencies.
- **Containerize the Application:** Provide a Dockerfile to make it easier to deploy the project in different environments.
- **Expand AI Capabilities:** Add support for other AI models and tasks, such as image segmentation and classification.
- **Improve Documentation:** Continue to improve the documentation with more examples and tutorials.

---

Thank you for your interest in Project Hospital! We hope you find it to be a valuable tool for your medical imaging projects. If you have any questions or feedback, please feel free to open an issue or submit a pull request.
