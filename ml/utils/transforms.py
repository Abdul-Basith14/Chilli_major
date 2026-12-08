"""Image preprocessing used during validation, testing, and inference."""

from torchvision import transforms as T


def get_eval_transforms(image_size: tuple[int, int] = (224, 224)) -> T.Compose:
    return T.Compose(
        [
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
