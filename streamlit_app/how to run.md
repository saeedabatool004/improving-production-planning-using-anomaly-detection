
## Name: Saeeda Batool
## Registeraton No. 2025886688

### How to Run the Streamlit Dashboard

#### 1. Create the Conda Environment
Create a new Conda environment and install the required libraries given in requirements.txt file. This helps avoid dependency issues.

#### 2. Activate the Environment
Activate the environment.

Example:
conda activate streamlit_env

#### 3. Navigate to the Project Directory
Use the cd command to navigate to the folder where the Streamlit project is located.

cd "path"

Note: Replace "path" with the actual path to your project folder.

#### 4. Run the Streamlit Dashboard
Start the dashboard using command:

streamlit run Home.py

Note: Home.py is the main file used to launch the dashboard.

#### 5. Run Visualizations Separately
Some visualizations used in the dissertation are not included in the Streamlit dashboard. To view them go to the following folder:

Production Anomaly Detection/streamlit_folder

Then run:

python visualizations.py

#### 6. Re-run the Entire Pipeline (Train Models from Scratch)
If you want to retrain all models and generate the outputs again from scratch:

1.  Delete the artifacts folder.
2.  Follow the required steps again for model training and generate artifacts.

#### 7. Train Models Manually
You can train the models directly from the Training Model page in the Streamlit dashboard. If you prefer to train the models manually run:

python train_all.py