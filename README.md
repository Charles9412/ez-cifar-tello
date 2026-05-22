# Tello CIFAR-10 Classifier

This project connects to a DJI Tello drone, reads the live camera stream, and runs image classification with your trained CIFAR-10 ResNet model stored in `modelo_cifar10_resnet_best.h5`.

## What this project does

- Connects to the Tello over Wi-Fi
- Takes off and hovers in place
- Starts the live video stream
- Resizes each frame to `32x32`
- Applies CIFAR-style preprocessing
- Runs your model on the frame
- Shows the predicted CIFAR-10 class live on screen
- Lands when you press `q`

## Project layout

```text
hands/
├── config.yaml
├── modelo_cifar10_resnet_best.h5   <- place your model here
├── requirements.txt
├── run.py
├── README.md
├── src/
│   ├── app.py
│   ├── config.py
│   ├── inference.py
│   ├── model.py
│   ├── preprocessing.py
│   └── tello_client.py
└── tests/
    └── test_preprocessing.py
```

## Important assumption

The app assumes the model was trained for standard CIFAR-10 classification with:

- input size `32x32x3`
- 10 output classes
- class order:
  - `airplane`
  - `automobile`
  - `bird`
  - `cat`
  - `deer`
  - `dog`
  - `frog`
  - `horse`
  - `ship`
  - `truck`

If your training used a different class order, preprocessing, or ResNet depth, update `config.yaml`.

## How model loading works

The loader tries two strategies:

1. Load `modelo_cifar10_resnet_best.h5` as a full saved Keras model
2. If that fails, build a CIFAR ResNet v1 from config and load the file as weights

Default fallback architecture:

- `type: cifar_resnet_v1`
- `depth: 20`

If your trained network was ResNet-32, ResNet-44, or ResNet-56, change `model.architecture.depth` in `config.yaml`.

## Install dependencies

Your current virtual environment already exists, but TensorFlow is not installed yet. Also, TensorFlow `2.15.1` needs `numpy 1.26.4`, so the environment should use the versions in `requirements.txt`.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Put the model file in place

Copy your trained weights/model file into the project root:

```text
modelo_cifar10_resnet_best.h5
```

If you want a different location, change `model.weights_path` in `config.yaml`.

## Connect to the drone

1. Power on the Tello
2. Connect the computer to the Tello Wi-Fi network
3. Keep the drone on the ground
4. Make sure no other program is already using the Tello stream

## Run the app

Camera-only mode:

```powershell
.\.venv\Scripts\python.exe run.py --no-takeoff
```

Takeoff and hover mode:

```powershell
.\.venv\Scripts\python.exe run.py --takeoff
```

If you run without a flag, the app uses whatever is set in `config.yaml`.

By default in config, the drone will:

1. connect
2. start the video stream
3. take off automatically
4. hover while running classification
5. land when you press `q`

When the app exits, it now prints a shutdown reason in the console, for example:

- `user_pressed_q`
- `startup_battery_check_failed`
- `exception: ...`

If the drone lands during cleanup, the app also prints `Landing because: ...`.

## Flight safety settings

These settings live in `config.yaml`:

- `tello.auto_takeoff`: if `true`, the app will take off automatically
- `tello.land_on_exit`: if `true`, quitting will attempt to land the drone
- `tello.minimum_battery_for_takeoff`: blocks takeoff below this battery level

If you want camera-only mode again, set:

```yaml
tello:
  auto_takeoff: false
```

The easiest way to switch modes is with the launch flags instead of editing config:

- `--no-takeoff`: keep the drone on the ground and just classify
- `--takeoff`: take off, hover, and classify

## Config options

### Model preprocessing

`config.yaml` supports:

- `divide_255`: scales pixels from `[0, 255]` to `[0, 1]`
- `cifar10_standard`: applies CIFAR-10 mean/std normalization
- `none`: no normalization

If predictions look wrong even though the model loads, the most likely cause is that preprocessing does not match training.

### ResNet depth

Supported fallback depths are the usual CIFAR ResNet v1 values such as:

- `20`
- `32`
- `44`
- `56`

These satisfy `(depth - 2) % 6 == 0`.

## Quick troubleshooting

### `ModuleNotFoundError: No module named 'tensorflow'`

Install the requirements:

```powershell
pip install -r requirements.txt
```

### The model file loads, but predictions are nonsense

Check:

- class order in `config.yaml`
- preprocessing mode in `config.yaml`
- fallback ResNet depth in `config.yaml`
- whether the `.h5` file is a full model or weights only

### The drone connects but video does not appear

Check:

- the PC is connected to the Tello Wi-Fi
- no other app is connected to the drone
- firewall is not blocking the stream

## Next step after this

Once you paste the `.h5` file into the folder, we can validate whether it loads as:

- a full saved model
- or weights for the fallback ResNet

If you want, the next iteration can also add:

- confidence thresholding
- automatic frame capture of predictions
- keyboard controls for the drone
- logging predictions to disk

## Collaborators

Guillermo Carlos Guerrero Camargo
Andrea Elizabeth Gongora Tun
erikjmm14
Jonathan Josefat Campos Sanchez
