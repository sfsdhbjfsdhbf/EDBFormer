# EDBFormer
Pytorch implementation of paper "Robust Image Watermarking via an Efficient Dual-Branch Transformer from a Frequency-Domain Perspective"




Note that this is a work in progress, and I was not yet able to fully reproduce the results of the original paper.

## Requirements

You need [Pytorch](https://pytorch.org/) 1.0 with TorchVision to run this.
If you want to use Tensorboard, you need to install TensorboardX and Tensorboard. This allows to use a subset of Tensorboard functionality to visualize the training. However, this is optional.
The code has been tested with Python 3.6+ and runs both on Ubuntu 16.04, 18.04 and Windows 10.

## Data

We use all images for training and 1,000 images for validation. Following the original paper, we chose 
those 10,000 + 1,000 images randomly from one of the mirflickr datasets and the coco datasets. 

The data directory has the following structure:
```
<data_root>/
  train/
    train_class/
      train_image1.jpg
      train_image2.jpg
      ...
  val/
    val_class/
      val_image1.jpg
      val_image2.jpg
      ...
```

```train_class``` and ```val_class``` folders are so that we can use the standard torchvision data loaders without change.

## Running

You will need to install the requirements, then run 
```
python main.py new --name <experiment_name> --data-dir <data_root> --batch-size <b> 
```
By default, tensorboard logging is disabled. To enable it, use the ```--tensorboard``` switch. 
If you want to continue from a training run, use 
```
python main.py continue --folder <incomplete_run_folder>
```
There are additional parameters for main.py. Use
```
python main.py --help
```
to see the description of all of the parameters.
Each run creates a folder in ./runs/<experiment_name date-and-time> and stores all the information about the run in there.


### Running with Noise Layers
You can specify noise layers configuration. To do so, use the ```--noise``` switch, following by configuration of noise layer or layers.
For instance, the command 
```
python main.py new --name 'combined-noise' --data-dir /data/ --batch-size 12 --noise  'crop((0.2,0.3),(0.4,0.5))+cropout((0
.11,0.22),(0.33,0.44))+dropout(0.2,0.3)+jpeg()'
```

For comparative experiments, please refer to the EDBFormer/Comparative Experiments




