
# !pip install -U gdown ultralytics scikit-learn albumentations

# |%%--%%| <bHFN5pSU94|X5aJUfNBu0>
r"""°°°
## 0. Download dataset
°°°"""
# |%%--%%| <X5aJUfNBu0|sEbRzoBtFm>

# # Download ICDAR 2003 dataset
# # https://drive.google.com/file/d/1kUy2tuH-kKBlFCNA0a9sqD2TG4uyvBnV/view
# !gdown 1kUy2tuH-kKBlFCNA0a9sqD2TG4uyvBnV
# !unzip -q icdar2003.zip -d datasets

# |%%--%%| <sEbRzoBtFm|xnaSDLg0aR>
r"""°°°
## 1. Import libraries
°°°"""
# |%%--%%| <xnaSDLg0aR|nezfbrK593>

# %pip install -q -U ultralytics

# |%%--%%| <nezfbrK593|kVgN9YvTSd>

import ultralytics

ultralytics.checks()

# |%%--%%| <kVgN9YvTSd|FRLnmDw5Db>

# You can run this to check if the model is working
# !yolo predict model=yolo11n.pt source='https://ultralytics.com/images/bus.jpg'

# |%%--%%| <FRLnmDw5Db|6qELFDQ3fD>

import os
import shutil
import xml.etree.ElementTree as ET

import yaml
from sklearn.model_selection import train_test_split

# |%%--%%| <6qELFDQ3fD|NyNZ12C1I5>
r"""°°°
## 2. Extract Data from XML and Store in YOLO format
°°°"""
# |%%--%%| <NyNZ12C1I5|QgDGgRY2rg>

def extract_data_from_xml(path):
    tree = ET.parse(path)
    root = tree.getroot()

    image_paths = []
    image_sizes = []
    image_labels = []
    bounding_boxes = []

    for image in root:
        bbs_of_image = []
        labels_of_image = []

        for bbs in image.findall("taggedRectangles"):
            for bb in bbs:
                # check non-alphabet and non-number
                if not bb[0].text.isalnum():
                    continue

                if "é" in bb[0].text.lower() or "ñ" in bb[0].text.lower():
                    continue

                bbs_of_image.append(
                    [
                        float(bb.attrib["x"]),
                        float(bb.attrib["y"]),
                        float(bb.attrib["width"]),
                        float(bb.attrib["height"]),
                    ]
                )
                labels_of_image.append(bb[0].text.lower())

        # Store
        image_paths.append(image[0].text)
        image_sizes.append((int(image[1].attrib["x"]), int(image[1].attrib["y"])))
        bounding_boxes.append(bbs_of_image)
        image_labels.append(labels_of_image)

    return image_paths, image_sizes, image_labels, bounding_boxes

# |%%--%%| <QgDGgRY2rg|IQA4FP0Wh1>

dataset_dir = "datasets/SceneTrialTrain"
words_xml_path = os.path.join(dataset_dir, "words.xml")
image_paths, image_sizes, image_labels, bounding_boxes = extract_data_from_xml(
    words_xml_path
)

# |%%--%%| <IQA4FP0Wh1|mITPach9vf>

print(f"Number of images: {len(image_paths)}")
print(f"Example image path: {image_paths[0]}")
print(f"Example image size: {image_sizes[0]}")
print(f"Example bounding boxes: {bounding_boxes[0][:2]}")
print(f"Example labels: {image_labels[0][:2]}")

# |%%--%%| <mITPach9vf|0UY6kQo3Bb>
r"""°°°
## 3. Convert to YOLO format
°°°"""
# |%%--%%| <0UY6kQo3Bb|wdZZQ0cZU4>

def convert_to_yolo_format(image_paths, image_sizes, bounding_boxes):
    yolo_data = []

    for image_path, image_size, bboxes in zip(image_paths, image_sizes, bounding_boxes):
        image_width, image_height = image_size

        yolo_labels = []

        for bbox in bboxes:
            x, y, w, h = bbox

            # Calculate normalized bounding box coordinates
            center_x = (x + w / 2) / image_width
            center_y = (y + h / 2) / image_height
            normalized_width = w / image_width
            normalized_height = h / image_height

            # Because we only have one class, we set class_id to 0
            class_id = 0

            # Convert to YOLO format
            yolo_label = f"{class_id} {center_x} {center_y} {normalized_width} {normalized_height}"
            yolo_labels.append(yolo_label)

        yolo_data.append((image_path, yolo_labels))

    return yolo_data

# |%%--%%| <wdZZQ0cZU4|x3qNJQ5Ebr>

# Define class labels
class_labels = ["text"]

# Convert data into YOLO format
yolo_data = convert_to_yolo_format(image_paths, image_sizes, bounding_boxes)

# |%%--%%| <x3qNJQ5Ebr|0g62XYGws7>
r"""°°°
## 4. Train, val, test split
°°°"""
# |%%--%%| <0g62XYGws7|i1KBCjfXU6>

seed = 0
val_size = 0.2
test_size = 0.125
is_shuffle = True
train_data, test_data = train_test_split(
    yolo_data,
    test_size=val_size,
    random_state=seed,
    shuffle=is_shuffle,
)
test_data, val_data = train_test_split(
    test_data,
    test_size=test_size,
    random_state=seed,
    shuffle=is_shuffle,
)

# |%%--%%| <i1KBCjfXU6|2JoN7wQ4vF>
r"""°°°
## 5. Save data
°°°"""
# |%%--%%| <2JoN7wQ4vF|6Ow2W20xji>

def save_data(data, src_img_dir, save_dir):
    # Create folder if not exists
    os.makedirs(save_dir, exist_ok=True)

    # Make images and labels folder
    os.makedirs(os.path.join(save_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "labels"), exist_ok=True)

    for image_path, yolo_labels in data:
        # Copy image to images folder
        shutil.copy(
            os.path.join(src_img_dir, image_path), os.path.join(save_dir, "images")
        )

        # Save labels to labels folder
        image_name = os.path.basename(image_path)
        image_name = os.path.splitext(image_name)[0]

        with open(os.path.join(save_dir, "labels", f"{image_name}.txt"), "w") as f:
            for label in yolo_labels:
                f.write(f"{label}\n")

# |%%--%%| <6Ow2W20xji|gkrcRZeUGl>

save_yolo_data_dir = "datasets/yolo_data"
os.makedirs(save_yolo_data_dir, exist_ok=True)
save_train_dir = os.path.join(save_yolo_data_dir, "train")
save_val_dir = os.path.join(save_yolo_data_dir, "val")
save_test_dir = os.path.join(save_yolo_data_dir, "test")

save_data(train_data, dataset_dir, save_train_dir)
save_data(test_data, dataset_dir, save_val_dir)
save_data(val_data, dataset_dir, save_test_dir)

# |%%--%%| <gkrcRZeUGl|7DLob6JbkX>
r"""°°°
## 6. Create yaml file
°°°"""
# |%%--%%| <7DLob6JbkX|WvVvHMI8dG>

data_yaml = {
    "path": "./datasets/yolo_data",
    "train": "train/images",
    "test": "test/images",
    "val": "val/images",
    "nc": 1,
    "names": class_labels,
}

yolo_yaml_path = os.path.join(save_yolo_data_dir, "data.yml")
with open(yolo_yaml_path, "w") as f:
    yaml.dump(data_yaml, f, default_flow_style=False)

# |%%--%%| <WvVvHMI8dG|nk1Ie0ZyXr>
r"""°°°
## 7. Training
°°°"""
# |%%--%%| <nk1Ie0ZyXr|o1Yk37io2r>

from ultralytics import YOLO

# Load a model
model = YOLO("yolo11m.pt")

# Train model
results = model.train(
    data=yolo_yaml_path,
    epochs=100,
    imgsz=640,
    cache=True,
    patience=20,
    plots=True,
)

# |%%--%%| <o1Yk37io2r|wwsYRSFNhN>
r"""°°°
## 8. Evaluation
°°°"""
# |%%--%%| <wwsYRSFNhN|epdmU0VcOp>

from ultralytics import YOLO

model_path = "runs/detect/train/weights/best.pt"
model = YOLO(model_path)

metrics = model.val()

# |%%--%%| <epdmU0VcOp|WBub8HC8nQ>
r"""°°°
## 9. Inference
°°°"""
# |%%--%%| <WBub8HC8nQ|an4pJjtO4u>

import json

import cv2
import matplotlib.pyplot as plt


def visualize_bbox(
    img_path, predictions, conf_thres=0.8, font=cv2.FONT_HERSHEY_SIMPLEX
):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    for prediction in predictions:
        conf_score = prediction["confidence"]

        if conf_score < conf_thres:
            continue

        bbox = prediction["box"]
        xmin = int(bbox["x1"])
        ymin = int(bbox["y1"])
        xmax = int(bbox["x2"])
        ymax = int(bbox["y2"])

        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3)

        text = f"{conf_score:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(text, font, 1, 2)

        cv2.rectangle(
            img,
            (xmin, ymin - text_height - 5),
            (xmin + text_width, ymin),
            (0, 255, 0),
            -1,
        )
        cv2.putText(img, text, (xmin, ymin - 5), font, 1, (0, 0, 0), 2)

    return img

# |%%--%%| <an4pJjtO4u|7HVoP6tPIs>

from ultralytics import YOLO

model_path = "runs/detect/train/weights/best.pt"
img_path = "datasets/SceneTrialTrain/apanar_06.08.2002/IMG_1255.JPG"
conf_thres = 0.75
model = YOLO(model_path)

# Run inference
results = model(img_path, verbose=False)
predictions = json.loads(results[0].to_json())
visualized_img = visualize_bbox(img_path, predictions, conf_thres)

plt.imshow(visualized_img)
plt.axis("off")
plt.show()

# |%%--%%| <7HVoP6tPIs|XyQhuGv8hr>


