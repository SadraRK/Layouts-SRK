# Layout

Yu group layout library using `gdsfactory`.
# Installation manual
## Isntall required programs
* This is the layout repo: https://github.com/Mengjie-Yu-Group/layout
* Install conda, python, and git (GitHub Desktop GUI)
*Clone the repo to Documents/GitHub/layout (GitHub Desktop will give you a guide when installed)
## Setting Python environment
* Open terminal or anaconda prompt
* Create and activate a new Python: 3.13.7 environment.
    conda create -n layout python=3.13.7
    conda activate layout
* Change directory to the * created layout folder
    cd Documents/GitHub/layout
* Install the required packages using the included txt file.
    pip install -r requirements.txt
* An error regarding gdspy installation may appear. Try the following two solutions and retry installing the packages.
    1. Fast way: Bring in a pre-built binay from conda forge. This might not work if the python version is too new.
        -c conda-forge gdspy
    2. Heavy, but fundamental way: Install Microsoft C++ build tools and reboot the computer.
        IMPORTANT: Select "Desktop development with C++" workload during installation.
* Try the fast way when similar errors appear while installing other packages. If not solved, ask AI.
    -c conda-forge XXXXX
* Check the gdsfactory version after all the packages are installed successfully. It should be version 9 to avoid errors.
## Run the python codes
* Make sure you can build a recent tapeout. Try the self-ref tapeout: https://github.com/Mengjie-Yu-Group/layout/blob/main/tapeout/ichr/2603_selfref.py
