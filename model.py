from typing import TYPE_CHECKING
from pathlib import Path
from collections.abc import Sequence, Mapping

import torch

# модуль с вспомогательными функциями находится на одном уровне с моделью
from .custom_modules.yolo_utils import letterbox, non_max_suppression, scale_coords
from .custom_modules.experimental import attempt_load

from vlmodels_types import CustomTorchModelProtocol, Detections
from vlmodels_types.protocol.custom_model_protocol import AllowedModelAttributeValue


if TYPE_CHECKING:
    from numpy.typing import NDArray
    

class Model(CustomTorchModelProtocol[Detections]):
    input_names = ["images"]
    output_names = ["output"]
    
    def __init__(self, **model_attributes: AllowedModelAttributeValue) -> None:
        """
        Инициализирует модель с заданными параметрами.

        Аргументы:
            **model_attributes: Словарь с возможными ключами:
                - 'iou_thres' (float): Порог Intersection over Union для non-max suppression.
                - 'conf_thres' (float): Порог уверенности для детекций.

            Параметры model_attributes могут поступать либо из пользовательского интерфейса Node-RED,
            либо из файла model_info.json (если model_attributes не передан или пуст).

        Атрибуты:
            height (int): Высота изображения в пикселях входного изображения.
            width (int): Ширина изображения в пикселях входного изображения.
            iou_thres (float): Порог IoU для non-max suppression.
            conf_thres (float): Порог уверенности для детекций.
            current_img_size (tuple[int, int] | None): Текущий размер изображения в формате (height, width).
        """
        self.iou_thres: float = model_attributes["iou_thres"]
        self.conf_thres: float = model_attributes["conf_thres"]
        
        self.height: int = 640
        self.width: int = 640
        self.current_img_size: tuple[int, int] | None = None    # (height, width)
    
    # ==== Доп. метод для torch-бэкенда (опционально) ====
    def build_torch_model(self, artifacts_path: Path, device: str) -> torch.nn.Module:
        model = attempt_load(artifacts_path / "weights.pt")
        model.to(device)
        model.eval()
        return model
    
    def preprocess(self, data: "NDArray") -> Mapping[str, torch.Tensor]:
        self.current_img_size = (data.shape[0], data.shape[1])
        image, _, _ = letterbox(data, (self.height, self.width), auto=False)
        tensor = torch.from_numpy(image)
        tensor = (tensor.permute(2, 0, 1).flip(0).unsqueeze(0) / 255).contiguous()
        return {self.input_names[0]: tensor}
        
    def postprocess(self, outputs: Mapping[str, torch.Tensor], categories: Sequence[str]) -> Detections:
        if self.output_names != list(outputs.keys()):
            raise ValueError("Output names mismatch")
        
        for name, tensor in outputs.items():
            pred = non_max_suppression(tensor, self.conf_thres, self.iou_thres)[0]
            pred[:, :4] = scale_coords(
                (self.height, self.width),
                pred[:, :4],
                (self.current_img_size[0], self.current_img_size[1]),
            ).round()

            bboxes = pred[:, :4].cpu().numpy().astype(int)
            labels = tuple(map(lambda x: categories[int(x)], pred[:, 5].cpu().numpy()))
            scores = pred[:, 4].cpu().numpy()
            return Detections(bboxes, labels, scores)
        
    def postprocess_torch(self, outputs: torch.Tensor, categories: Sequence[str]) -> Detections:
        pred = non_max_suppression(outputs, self.conf_thres, self.iou_thres)[0]
        pred[:, :4] = scale_coords(
            (self.height, self.width),
            pred[:, :4],
            (self.current_img_size[0], self.current_img_size[1]),
        ).round()

        bboxes = pred[:, :4].cpu().numpy().astype(int)
        labels = tuple(map(lambda x: categories[int(x)], pred[:, 5].cpu().numpy()))
        scores = pred[:, 4].cpu().numpy()
        return Detections(bboxes, labels, scores)

