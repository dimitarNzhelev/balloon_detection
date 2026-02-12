print("Preparing the env")
!pip install ultralytics pillow-heif -q
import os
import shutil
from google.colab import drive
from ultralytics import YOLO

drive.mount('/content/drive')
!rm -rf /content/dataset_balloons /content/datasets
zip_path = "/content/drive/MyDrive/Kamikadze/dataset_balloons.zip"

print("Extracting the data")
!unzip -q "{zip_path}" -d "/content/dataset_balloons"

base_path = "/content/dataset_balloons"
if os.path.exists(os.path.join(base_path, "dataset_balloons")):
    base_path = os.path.join(base_path, "dataset_balloons")

print(f"Path to data: {base_path}")

# Creating data.yaml based on the path
config_path = "/content/dataset_balloons/data.yaml"
yaml_content = f"""
path: {base_path}
train: train/images
val: val/images
nc: 1
names: ['balloon']
"""
with open(config_path, "w") as f:
    f.write(yaml_content)

print("Starting the training...")
model = YOLO('yolo11n.pt')

model.train(
    data=config_path,
    epochs=60,
    imgsz=800,
    batch=16,
    device=0,

   
    cls=4.0,           # High penalty for False Positives
    box=7.5,           # precission of the box
    close_mosaic=20,   # closing the mosiac earlier 

    # Params for the env simulation
    hsv_h=0.015,       # Color deviation
    hsv_s=0.7,         # saturation
    hsv_v=0.4,         # Brightness
    scale=0.9,         # making the objects smaller
    fliplr=0.5,        # Horizontal flip
    mosaic=1.0,        # Mosaic Augmentation

    project='/content/runs/detect',
    name='balloon_hunter_final'
)

# BACKUP TO DRIVE
print("Saving to drive...")
final_model_path = "/content/runs/detect/balloon_hunter_final/weights/best.pt"
drive_backup = "/content/drive/MyDrive/Kamikaze/Final_Balloon_Model/best_balloon_n.pt"
os.makedirs(os.path.dirname(drive_backup), exist_ok=True)
shutil.copy(final_model_path, drive_backup)

print(f"Done, the model is in the Drive folder: {drive_backup}")
