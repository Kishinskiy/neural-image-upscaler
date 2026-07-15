import os
import sys
import glob
import argparse
import torch
import torch.nn as nn
import numpy as np
from PIL import Image


# ==============================================================================
# АРХИТЕКТУРА СЕТИ RRDBNet
# ==============================================================================
class ResidualDenseBlock_5C(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super(ResidualDenseBlock_5C, self).__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock_5C(nf, gc, bias)
        self.rdb2 = ResidualDenseBlock_5C(nf, gc, bias)
        self.rdb3 = ResidualDenseBlock_5C(nf, gc, bias)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=6, gc=32, scale=4):
        super(RRDBNet, self).__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1, bias=True)
        self.body = nn.Sequential(*[RRDB(nf, gc, bias=True) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        fea = self.conv_first(x)
        body_fea = self.conv_body(self.body(fea))
        fea = fea + body_fea

        fea = self.lrelu(self.conv_up1(nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))
        fea = self.lrelu(self.conv_up2(nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))

        out = self.conv_last(self.lrelu(self.conv_hr(fea)))
        return out


# ==============================================================================
# ЛОГИКА ПРИЛОЖЕНИЯ
# ==============================================================================
def get_computation_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def download_and_load_model(device):
    model_path = "RealESRGAN_x4plus_anime_6B.pth"
    if not os.path.exists(model_path):
        print(f"--> КРИТИЧЕСКАЯ ОШИБКА: Файл весов '{model_path}' не найден!")
        sys.exit(1)

    model = RRDBNet(in_nc=3, out_nc=3, nf=64, nb=6, gc=32, scale=4)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)

    if 'params_ema' in state_dict:
        model.load_state_dict(state_dict['params_ema'], strict=True)
    elif 'params' in state_dict:
        model.load_state_dict(state_dict['params'], strict=True)
    else:
        model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model.to(device)


def parse_arguments():
    """ Разбирает аргументы командной строки с поддержкой флагов масштабирования """
    parser = argparse.ArgumentParser(description="ИИ Апскейлер текстур Quake / Half-Life")
    parser.add_argument("path", nargs="?", default="", help="Путь к папке с PNG текстурами")
    parser.add_argument(
        "-s", "--scale",
        type=int,
        choices=[4, 8, 16],
        default=4,
        help="Множитель увеличения текстур: 4, 8 или 16 (по умолчанию: 4)"
    )

    # Используем parse_known_args, чтобы избежать конфликтов при вызове из специфических IDE
    args, unknown = parser.parse_known_args()

    user_path = args.path.strip()
    if not user_path:
        print("Укажите путь к папке с PNG текстурами:")
        user_path = input("Путь: ").strip()

    return os.path.abspath(user_path), args.scale


def process_image_through_model(img_pil, model, device):
    img_rgb = img_pil.convert("RGB")
    img_np = np.array(img_rgb).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(np.transpose(img_np, (2, 0, 1))).unsqueeze(0).to(device)

    with torch.no_grad():
        output_tensor = model(img_tensor)

    output_np = output_tensor.squeeze().float().cpu().clamp_(0, 1).numpy()
    if output_np.ndim == 2:
        output_np = np.expand_dims(output_np, axis=0)

    output_np = np.transpose(output_np, (1, 2, 0))
    return Image.fromarray((output_np * 255.0).astype(np.uint8))


def main():
    # Извлекаем и путь к папке, и множитель шкалы из консоли
    target_dir, scale_factor = parse_arguments()

    if not os.path.exists(target_dir):
        print(f"Ошибка: Путь не существует: {target_dir}")
        return

    files = glob.glob(os.path.join(target_dir, "*.png"))
    if not files:
        print(f"PNG файлы в папке {target_dir} не найдены.")
        return

    # Динамическое имя папки под выбранный флаг масштаба
    output_dir = os.path.join(target_dir, f"upscaled_x{scale_factor}")
    os.makedirs(output_dir, exist_ok=True)

    device = get_computation_device()

    # Настройка логов GPU
    if device.type == "mps":
        print(f"PyTorch успешно работает на GPU Apple Silicon! Выбран режим укрупнения: x{scale_factor}")
    elif device.type == "cuda":
        print(f"PyTorch успешно работает на GPU NVIDIA! Выбран режим укрупнения: x{scale_factor}")
    else:
        print(f"PyTorch работает на CPU. Выбран режим укрупнения: x{scale_factor}")

    model = download_and_load_model(device)

    print(f"\nНайдено изображений для ИИ-апскейлинга: {len(files)}")
    print(f"Результаты будут сохранены в: {output_dir}\n")

    for idx, file_path in enumerate(files, 1):
        filename = os.path.basename(file_path)
        if "upscaled" in filename:
            continue

        try:
            orig_img = Image.open(file_path)
            has_alpha = 'A' in orig_img.getbands()

            # --- СТРАТЕГИЯ АПСКЕЙЛИНГА НА ОСНОВЕ ПАРАМЕТРА ---
            if scale_factor == 4:
                output_img = process_image_through_model(orig_img, model, device)
            elif scale_factor == 8:
                x4_img = process_image_through_model(orig_img, model, device)
                target_size = (orig_img.size[0] * 2, orig_img.size[1] * 2)
                output_img = x4_img.resize(target_size, Image.Resampling.LANCZOS)
            elif scale_factor == 16:
                x4_img = process_image_through_model(orig_img, model, device)
                output_img = process_image_through_model(x4_img, model, device)
            else:
                print(f"Неподдерживаемый масштаб: {scale_factor}.")
                return

            if has_alpha:
                alpha = orig_img.getchannel('A')
                alpha_resized = alpha.resize(output_img.size, Image.Resampling.NEAREST)
                output_img.putalpha(alpha_resized)

            base_name, _ = os.path.splitext(filename)
            save_path = os.path.join(output_dir, f"{base_name}_x{scale_factor}.png")
            output_img.save(save_path, "PNG")

            print(
                f"[{idx}/{len(files)}] Успешно: {filename} ({orig_img.size[0]}x{orig_img.size[1]} -> {output_img.size[0]}x{output_img.size[1]})")
        except Exception as e:
            print(f"Ошибка при обработке {filename}: {e}")

    print(f"\nГотово! Все изображения сохранены в папку x{scale_factor}.")


if __name__ == "__main__":
    main()
import os
import sys
import glob
import argparse
import torch
import torch.nn as nn
import numpy as np
from PIL import Image


# ==============================================================================
# АРХИТЕКТУРА СЕТИ RRDBNet
# ==============================================================================
class ResidualDenseBlock_5C(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super(ResidualDenseBlock_5C, self).__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock_5C(nf, gc, bias)
        self.rdb2 = ResidualDenseBlock_5C(nf, gc, bias)
        self.rdb3 = ResidualDenseBlock_5C(nf, gc, bias)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=6, gc=32, scale=4):
        super(RRDBNet, self).__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1, bias=True)
        self.body = nn.Sequential(*[RRDB(nf, gc, bias=True) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        fea = self.conv_first(x)
        body_fea = self.conv_body(self.body(fea))
        fea = fea + body_fea

        fea = self.lrelu(self.conv_up1(nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))
        fea = self.lrelu(self.conv_up2(nn.functional.interpolate(fea, scale_factor=2, mode='nearest')))

        out = self.conv_last(self.lrelu(self.conv_hr(fea)))
        return out


# ==============================================================================
# ЛОГИКА ПРИЛОЖЕНИЯ
# ==============================================================================
def get_computation_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def download_and_load_model(device):
    model_path = "RealESRGAN_x4plus_anime_6B.pth"
    if not os.path.exists(model_path):
        print(f"--> КРИТИЧЕСКАЯ ОШИБКА: Файл весов '{model_path}' не найден!")
        sys.exit(1)

    model = RRDBNet(in_nc=3, out_nc=3, nf=64, nb=6, gc=32, scale=4)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)

    if 'params_ema' in state_dict:
        model.load_state_dict(state_dict['params_ema'], strict=True)
    elif 'params' in state_dict:
        model.load_state_dict(state_dict['params'], strict=True)
    else:
        model.load_state_dict(state_dict, strict=True)

    model.eval()
    return model.to(device)


def parse_arguments():
    """ Разбирает аргументы командной строки с поддержкой флагов масштабирования """
    parser = argparse.ArgumentParser(description="ИИ Апскейлер текстур Quake / Half-Life")
    parser.add_argument("path", nargs="?", default="", help="Путь к папке с PNG текстурами")
    parser.add_argument(
        "-s", "--scale",
        type=int,
        choices=[4, 8, 16],
        default=4,
        help="Множитель увеличения текстур: 4, 8 или 16 (по умолчанию: 4)"
    )

    # Используем parse_known_args, чтобы избежать конфликтов при вызове из специфических IDE
    args, unknown = parser.parse_known_args()

    user_path = args.path.strip()
    if not user_path:
        print("Укажите путь к папке с PNG текстурами:")
        user_path = input("Путь: ").strip()

    return os.path.abspath(user_path), args.scale


def process_image_through_model(img_pil, model, device):
    img_rgb = img_pil.convert("RGB")
    img_np = np.array(img_rgb).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(np.transpose(img_np, (2, 0, 1))).unsqueeze(0).to(device)

    with torch.no_grad():
        output_tensor = model(img_tensor)

    output_np = output_tensor.squeeze().float().cpu().clamp_(0, 1).numpy()
    if output_np.ndim == 2:
        output_np = np.expand_dims(output_np, axis=0)

    output_np = np.transpose(output_np, (1, 2, 0))
    return Image.fromarray((output_np * 255.0).astype(np.uint8))


def main():
    # Извлекаем и путь к папке, и множитель шкалы из консоли
    target_dir, scale_factor = parse_arguments()

    if not os.path.exists(target_dir):
        print(f"Ошибка: Путь не существует: {target_dir}")
        return

    files = glob.glob(os.path.join(target_dir, "*.png"))
    if not files:
        print(f"PNG файлы в папке {target_dir} не найдены.")
        return

    # Динамическое имя папки под выбранный флаг масштаба
    output_dir = os.path.join(target_dir, f"upscaled_x{scale_factor}")
    os.makedirs(output_dir, exist_ok=True)

    device = get_computation_device()

    # Настройка логов GPU
    if device.type == "mps":
        print(f"PyTorch успешно работает на GPU Apple Silicon! Выбран режим укрупнения: x{scale_factor}")
    elif device.type == "cuda":
        print(f"PyTorch успешно работает на GPU NVIDIA! Выбран режим укрупнения: x{scale_factor}")
    else:
        print(f"PyTorch работает на CPU. Выбран режим укрупнения: x{scale_factor}")

    model = download_and_load_model(device)

    print(f"\nНайдено изображений для ИИ-апскейлинга: {len(files)}")
    print(f"Результаты будут сохранены в: {output_dir}\n")

    for idx, file_path in enumerate(files, 1):
        filename = os.path.basename(file_path)
        if "upscaled" in filename:
            continue

        try:
            orig_img = Image.open(file_path)
            has_alpha = 'A' in orig_img.getbands()

            # --- СТРАТЕГИЯ АПСКЕЙЛИНГА НА ОСНОВЕ ПАРАМЕТРА ---
            if scale_factor == 4:
                output_img = process_image_through_model(orig_img, model, device)
            elif scale_factor == 8:
                x4_img = process_image_through_model(orig_img, model, device)
                target_size = (orig_img.size[0] * 2, orig_img.size[1] * 2)
                output_img = x4_img.resize(target_size, Image.Resampling.LANCZOS)
            elif scale_factor == 16:
                x4_img = process_image_through_model(orig_img, model, device)
                output_img = process_image_through_model(x4_img, model, device)
            else:
                print(f"Неподдерживаемый масштаб: {scale_factor}.")
                return

            if has_alpha:
                alpha = orig_img.getchannel('A')
                alpha_resized = alpha.resize(output_img.size, Image.Resampling.NEAREST)
                output_img.putalpha(alpha_resized)

            base_name, _ = os.path.splitext(filename)
            save_path = os.path.join(output_dir, f"{base_name}_x{scale_factor}.png")
            output_img.save(save_path, "PNG")

            print(
                f"[{idx}/{len(files)}] Успешно: {filename} ({orig_img.size[0]}x{orig_img.size[1]} -> {output_img.size[0]}x{output_img.size[1]})")
        except Exception as e:
            print(f"Ошибка при обработке {filename}: {e}")

    print(f"\nГотово! Все изображения сохранены в папку x{scale_factor}.")


if __name__ == "__main__":
    main()
