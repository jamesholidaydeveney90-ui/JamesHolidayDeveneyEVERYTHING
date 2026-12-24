# Install the only external dependency
pip install numpy

# Run the standalone file (from the folder containing omnifold_sdk_complete.py)
python3 omnifold_sdk_complete.py -v

# Or, if you unzipped the modular package:
unzip omnifold_sdk.zip
python3 -m unittest discover -s omnifold_sdk/tests -v
