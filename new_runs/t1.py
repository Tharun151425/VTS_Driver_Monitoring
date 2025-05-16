from ultralytics import YOLO

model = YOLO('yolo11n.pt')
model.export(format='ncnn')  # This creates 'yolo11n_ncnn_model'
