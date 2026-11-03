import argparse
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np
from matplotlib import pyplot as plt

import nibabel as nib
from PIL import Image
from skimage.transform import resize
import pydicom
import pandas as pd
from scipy.interpolate import interp1d
import cv2 as cv
import torch
from loguru import logger

from DSASequence import DSASequence


def configure_logging(level: str = "INFO") -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        colorize=sys.stderr.isatty(),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )


def load_and_preprocess_dicom(img_path, desired_frame_interval = 250):
    ds = pydicom.dcmread(img_path, defer_size="1 KB", stop_before_pixels=False, force=True)
    assert 2 ** (ds.BitsStored - 1) < ds.pixel_array.max() < 2 ** ds.BitsStored, \
        "Error: bits stored: {}, pixel value max: {}".format(ds.BitsStored, ds.pixel_array.max())

    cum_time_vector = None
    if ('FrameTimeVector' in ds) and (ds.FrameTimeVector is not None):
        if len(ds.FrameTimeVector) != ds.NumberOfFrames:
            logger.warning(
                "Number of Frames ({}) does not match frame time vector length ({}): {}",
                ds.NumberOfFrames,
                len(ds.FrameTimeVector),
                ds.FrameTimeVector,
            )
            ds.FrameTimeVector = ds.FrameTimeVector[:ds.NumberOfFrames]
        cum_time_vector = np.cumsum(ds.FrameTimeVector)
    elif 'FrameTime' in ds:
        cum_time_vector = int(ds.FrameTime) * np.array(range(ds.NumberOfFrames))
    else:
        logger.error("Missing time info: {}", img_path)

    seq = ds.pixel_array
    if cum_time_vector is not None:
        non_duplicated_frame_indices = np.where(~pd.DataFrame(cum_time_vector).duplicated())
        cum_time_vector = cum_time_vector[non_duplicated_frame_indices]
        seq = ds.pixel_array[non_duplicated_frame_indices]
        # remove the first frame as it is most likely a non-contrast frame or an un-subtracted frame
        cum_time_vector, seq = cum_time_vector[1:], seq[1:]

        interp = interp1d(cum_time_vector, seq, axis=0)
        seq = interp(np.arange(cum_time_vector[0], cum_time_vector[-1], desired_frame_interval))

    seq = np.transpose(255 * (seq.astype(np.float32) / (2 ** ds.BitsStored - 1)), (1, 2, 0))

    return seq


def load_image(img_path, img_size, desired_frame_interval = 250):
    if '.nii' in img_path:
        img_obj = nib.load(img_path)
        img = np.transpose(img_obj.get_fdata(), (1, 0, 2))
    elif '.dcm' in img_path:
        img = load_and_preprocess_dicom(img_path, desired_frame_interval=desired_frame_interval)
    else:
        img = np.asarray(Image.open(img_path))

    newW, newH = img_size, img_size
    assert newW > 0 and newH > 0, 'Image size is too small, resized images would have no pixel'

    if img.ndim == 2:
        img = img[np.newaxis, ...]
        img = resize(img, (img.shape[0], newW, newH), anti_aliasing=False, preserve_range=True)
    else:
        img = np.transpose(img, (2, 0, 1))
        img = resize(img, (img.shape[0], newW, newH), anti_aliasing=False, preserve_range=True)
        img = img[:, np.newaxis, ...]
    img = img / 255

    return img


def default_maps_path(out_img: Union[str, Path]) -> Path:
    """Parameter archive written beside the perfusion figure."""
    return Path(out_img).with_suffix(".npz")


def save_perfusion_maps(
    path: Union[str, Path],
    dsa: DSASequence,
    minip: np.ndarray,
    source_dcm: Union[str, Path],
) -> Path:
    """Write float perfusion arrays next to the figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        cbv=np.asarray(dsa.CBV(), dtype=np.float32),
        cbf=np.asarray(dsa.CBF(), dtype=np.float32),
        mtt=np.asarray(dsa.MTT(), dtype=np.float32),
        tmax=np.asarray(dsa.Tmax(), dtype=np.float32),
        aif=np.asarray(dsa.AIF(), dtype=np.float32),
        time=np.asarray(dsa.Time(), dtype=np.float32),
        minip=np.asarray(minip),
        source_dcm=str(source_dcm),
    )
    return path


def process_dicom(
    in_dcm: Union[str, Path],
    out_img: Union[str, Path] = "./perfusion_parameters.png",
    model_path: Union[str, Path] = "./models/best_model_ica_top.pt",
    device: str = "cuda",
    desired_frame_interval: int = 250,
    baseline_frames: int = 3,
    model: Optional[torch.nn.Module] = None,
    maps_out: Optional[Union[str, Path]] = None,
    save_maps: bool = True,
) -> Path:
    """Run perfDSA on one DICOM and write the perfusion figure and parameter archive.

    The archive is written beside the PNG (same directory and stem, ``.npz``)
    unless ``maps_out`` is set. Pass ``save_maps=False`` to keep the figure only.
    """
    in_dcm = Path(in_dcm)
    out_img = Path(out_img)
    out_img.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Processing {}", in_dcm)
    frames = load_and_preprocess_dicom(
        str(in_dcm), desired_frame_interval=desired_frame_interval
    )
    dsa = DSASequence(
        frames,
        frame_interval=desired_frame_interval / 1000.0,
        baseline_frames=baseline_frames,
        device=device,
    )
    (_, aif_mask) = dsa.sample_AIF_from_perfDSA(
        str(model_path), device=device, model=model
    )

    minip = cv.cvtColor(dsa.MINIP(), cv.COLOR_GRAY2BGR).astype(np.uint8)
    contours, _ = cv.findContours(aif_mask.astype(np.uint8), cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    if contours:
        cv.drawContours(minip, max(contours, key=cv.contourArea), -1, (255, 0, 0), thickness=2)

    fig, ax = plt.subplots(2, 3, figsize=(16, 10), tight_layout=True)
    im = np.empty_like(ax, dtype=object)
    ax[0, 0].plot(dsa.Time(), dsa.AIF())
    ax[0, 0].set(title="AIF", ylabel="Dye concentration [a.u.]", xlabel="Time (s)")

    im[1, 0] = ax[1, 0].imshow(minip)
    ax[1, 0].set(title="MINIP", xticks=[], yticks=[])

    im[0, 1] = ax[0, 1].imshow(dsa.CBV(), cmap="jet")
    ax[0, 1].set(title="CBV", xticks=[], yticks=[])
    fig.colorbar(im[0, 1], ax=ax[0, 1], orientation="vertical", fraction=0.046, pad=0.04)

    im[1, 1] = ax[1, 1].imshow(dsa.CBF(), cmap="jet")
    ax[1, 1].set(title="CBF", xticks=[], yticks=[])
    fig.colorbar(im[1, 1], ax=ax[1, 1], orientation="vertical", fraction=0.046, pad=0.04)

    im[0, 2] = ax[0, 2].imshow(dsa.MTT(), cmap="jet")
    ax[0, 2].set(title="MTT", xticks=[], yticks=[])
    fig.colorbar(im[0, 2], ax=ax[0, 2], orientation="vertical", fraction=0.046, pad=0.04)

    im[1, 2] = ax[1, 2].imshow(dsa.Tmax(), cmap="jet")
    ax[1, 2].set(title="Tmax", xticks=[], yticks=[])
    fig.colorbar(im[1, 2], ax=ax[1, 2], orientation="vertical", fraction=0.046, pad=0.04)

    fig.suptitle("Perfusion parameters")
    plt.savefig(out_img, dpi=300)
    plt.close(fig)
    logger.info("Perfusion figure written to {}", out_img)

    if save_maps:
        maps_path = Path(maps_out) if maps_out is not None else default_maps_path(out_img)
        save_perfusion_maps(maps_path, dsa, minip, in_dcm)
        logger.info("Parameter archive written to {}", maps_path)

    return out_img


def get_args():
    parser = argparse.ArgumentParser(description='perfDSA to compute perfusion cerebral DSA')
    parser.add_argument('-i', dest='in_dcm', help='Input dicom file to be processed.')
    parser.add_argument('-o', dest='out_img', default='./perfusion_parameters.png', help='Output image path.')
    parser.add_argument('-m', dest='model_path', default="./models/best_model_ica_top.pt", help='Path to the ICA top segmentation model.')
    parser.add_argument('-d', dest='device', default='cuda', help='Device to run the model on (e.g., "cuda" or "cpu").')
    parser.add_argument('-f', dest='desired_frame_interval', default=250, type=int, help='Desired frame interval in ms for the uniformly-timed sequence.')
    parser.add_argument(
        '-b',
        '--baseline-frames',
        dest='baseline_frames',
        default=3,
        type=int,
        help='Number of initial pre-contrast frames used for robust per-pixel baseline estimation (default: 3).',
    )
    parser.add_argument(
        '--maps-out',
        default=None,
        help='Parameter archive (.npz). Default: the PNG path with a .npz suffix, in the same directory.',
    )
    parser.add_argument(
        '--no-maps',
        action='store_true',
        help='Write the perfusion figure only, without the .npz archive.',
    )
    return parser.parse_args()


if __name__ == '__main__':
    configure_logging()
    args = get_args()
    process_dicom(
        in_dcm=args.in_dcm,
        out_img=args.out_img,
        model_path=args.model_path,
        device=args.device,
        desired_frame_interval=args.desired_frame_interval,
        baseline_frames=args.baseline_frames,
        maps_out=args.maps_out,
        save_maps=not args.no_maps,
    )
    logger.info("Done!")
