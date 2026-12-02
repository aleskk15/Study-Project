import os
import random
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


class AppleClassifierCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.featurizer = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.featurizer(x)
        return self.classifier(x).squeeze(1)


class CiderSqueezyPLC:
    def __init__(self, data_dir="data", ckpt_path="checkpoints/cider_cnn_ckpt.pth", img_size=128):
        self.data_dir = data_dir
        self.ckpt_path = ckpt_path
        self.img_size = img_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        self.model = AppleClassifierCNN().to(self.device)
        self.class_to_idx = {"bad": 0, "good": 1}
        self.good_idx = 1
        self._load_checkpoint()

        self.image_pool = self._collect_images()
        random.shuffle(self.image_pool)
        self.batch_queue = list(self.image_pool)
        self.total_batch_size = len(self.batch_queue)
        self.loop_batch = False  # False = pasa una vez cada imagen; True = cicla infinito

        # Input signals (DI / AI)
        self.inputs = {
            "S_Start": False,
            "S_Stop": False,
            "S_Apple_Sensor": False,
            "AI_Apple_OK": False,
            "S_Tank_High": False,
            "S_Tank_Low": True,
            "S_Bottle_Present": True,
            "Mode_QC_Bypass": False,  # False = filtro de calidad ON, True = modo Flim & Flam sin filtro
        }

        # Output signals (DO / Alarms)
        self.outputs = {
            "M_Conveyor": False,
            "V_Reject_Actuator": False,
            "M_Crusher": False,
            "V_Fill_Valve": False,
            "Alarm_Overload": False,
        }

        # Contadores y variables de proceso
        self.good_count = 0
        self.rejected_count = 0
        self.pressed_count = 0
        self.bottles_filled = 0
        self.tank_level = 15.0      # Porcentaje 0..100
        self.overload_risk = 0.0   # Sube si entra fruta defectuosa sin filtro
        self.current_img_path = None
        self.last_confidence = 0.0
        self.last_status = "IDLE"
        self.history_log = []      # Lista de tuplas (buenas, rechazadas, nivel_tanque)

    def _load_checkpoint(self):
        if os.path.exists(self.ckpt_path):
            ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            if "class_to_idx" in ckpt:
                self.class_to_idx = ckpt["class_to_idx"]
                self.good_idx = self.class_to_idx.get("good", 1)
        self.model.eval()

    def _collect_images(self):
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        files = []
        for sub in ("good", "bad"):
            folder = os.path.join(self.data_dir, sub)
            if os.path.isdir(folder):
                for fname in os.listdir(folder):
                    if fname.lower().endswith(exts):
                        files.append(os.path.join(folder, fname))
        return files

    def predict_image(self, img_path):
        img = Image.open(img_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.model(tensor)
            prob_good = torch.sigmoid(logit).item()

        if self.good_idx == 1:
            is_good = prob_good >= 0.5
            confidence = prob_good if is_good else (1.0 - prob_good)
        else:
            prob_bad = prob_good
            is_good = prob_bad < 0.5
            confidence = (1.0 - prob_bad) if is_good else prob_bad

        return is_good, confidence

    def start(self):
        self.inputs["S_Start"] = True
        self.inputs["S_Stop"] = False

    def stop(self):
        self.inputs["S_Start"] = False
        self.inputs["S_Stop"] = True
        self.inputs["S_Apple_Sensor"] = False
        for k in self.outputs:
            self.outputs[k] = False
        self.last_status = "STOPPED"

    def reset_batch(self):
        self.image_pool = self._collect_images()
        random.shuffle(self.image_pool)
        self.batch_queue = list(self.image_pool)
        self.total_batch_size = len(self.batch_queue)
        self.good_count = 0
        self.rejected_count = 0
        self.pressed_count = 0
        self.bottles_filled = 0
        self.tank_level = 15.0
        self.overload_risk = 0.0
        self.current_img_path = None
        self.last_confidence = 0.0
        self.last_status = "BATCH READY"

    def step_cycle(self):
        if not self.inputs["S_Start"] or self.inputs["S_Stop"]:
            self.outputs["M_Conveyor"] = False
            self.outputs["M_Crusher"] = False
            self.outputs["V_Fill_Valve"] = False
            return

        if not self.batch_queue:
            if self.loop_batch and self.image_pool:
                self.batch_queue = list(self.image_pool)
                random.shuffle(self.batch_queue)
            else:
                self.outputs["M_Conveyor"] = False
                self.outputs["M_Crusher"] = False
                self.outputs["V_Fill_Valve"] = False
                self.inputs["S_Start"] = False
                self.last_status = f"BATCH FINISHED ({self.total_batch_size} apples processed)"
                return

        # 1. Banda y detección de la siguiente manzana del lote
        self.outputs["M_Conveyor"] = True
        self.inputs["S_Apple_Sensor"] = True
        img_path = self.batch_queue.pop(0)
        self.current_img_path = img_path

        is_good, conf = self.predict_image(img_path)
        self.inputs["AI_Apple_OK"] = is_good
        self.last_confidence = conf

        # 2. Decisión de calidad vs. Bypass de Flim & Flam
        qc_active = not self.inputs["Mode_QC_Bypass"]
        if qc_active and not is_good:
            self.outputs["V_Reject_Actuator"] = True
            self.outputs["M_Crusher"] = False
            self.rejected_count += 1
            self.overload_risk = max(0.0, self.overload_risk - 5.0)
            self.last_status = f"REJECTED (Bad apple, conf={conf:.2f})"
        else:
            self.outputs["V_Reject_Actuator"] = False
            self.outputs["M_Crusher"] = True
            self.good_count += 1
            self.pressed_count += 1

            if not is_good and self.inputs["Mode_QC_Bypass"]:
                self.overload_risk = min(100.0, self.overload_risk + 18.0)
                self.last_status = f"BYPASS PASSED (Bad apple in Flim&Flam mode, conf={conf:.2f})"
            else:
                self.overload_risk = max(0.0, self.overload_risk - 2.0)
                self.last_status = f"ACCEPTED & PRESSED (Good apple, conf={conf:.2f})"

            # 3. Tanque y embotellado
            self.tank_level = min(100.0, self.tank_level + 4.5)
            if self.inputs["S_Bottle_Present"] and self.tank_level >= 10.0:
                self.outputs["V_Fill_Valve"] = True
                self.tank_level = max(0.0, self.tank_level - 3.0)
                self.bottles_filled += 1
            else:
                self.outputs["V_Fill_Valve"] = False

        self.inputs["S_Tank_High"] = self.tank_level >= 85.0
        self.inputs["S_Tank_Low"] = self.tank_level <= 20.0
        self.outputs["Alarm_Overload"] = self.overload_risk >= 60.0 or self.inputs["S_Tank_High"]

        self.history_log.append((self.good_count, self.rejected_count, self.tank_level))