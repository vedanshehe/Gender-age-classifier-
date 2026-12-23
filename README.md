# Age and Gender Classification

Offline computer vision demo that runs a bundled OpenCV DNN face detector and two pretrained Caffe CNNs on a CPU. It detects faces, clips each bounding box to the image, and normalizes the padded crop using the pretrained classifiers' channel means.

## Quick start

Use Python 3.10–3.13.

```sh
python -m venv .venv
# Activate the environment before installing dependencies.
python -m pip install -r requirements.txt
python detect.py --image man1.jpg --json --output annotated.png
python -m unittest discover -s tests -v
```

Use `--image` by itself for a preview window, or run `python detect.py` for the webcam. Press Q or Esc to close the camera preview. `--json` and `--output` work without a display. Model paths are relative to the script, so the CLI can run from any working directory.

The JSON contains clipped pixel coordinates, face detector scores, model labels, and CPU inference time for the supplied image. Timing excludes input decoding, model loading, rendering, and output writing. Repeat on the same image and device when comparing measurements. CI tests a bundled image with the actual weights, a blank image, missing input, and invalid box clipping.

## Model limitations

Age output is a coarse bucket. The second model emits one of two legacy training labels based on appearance. These outputs cannot establish anyone's age or gender identity. No labeled evaluation, accuracy estimate, or fairness analysis is provided. The bundled samples demonstrate inference only. Use the project as an educational demo and avoid using its predictions for consequential decisions.
