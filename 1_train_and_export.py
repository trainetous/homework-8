import h2o
from h2o.automl import H2OAutoML
import os
import shutil
import zipfile

def handle_glm_mojo(mojo_path, output_zip):
    """Special handling for GLM MOJO which is a single file"""
    # GLM MOJO is already a zip file, just copy it
    if mojo_path.endswith('.zip'):
        shutil.copy(mojo_path, output_zip)
    else:
        # If not a zip, package it as one
        with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as z:
            z.write(mojo_path, os.path.basename(mojo_path))

def handle_standard_mojo(mojo_path, output_zip):
    """Handle non-GLM models that produce directory structures"""
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(mojo_path):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, mojo_path)
                z.write(file_path, arcname)

def verify_mojo(zip_path, is_glm):
    """Simplified verification that works for both GLM and non-GLM"""
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            contents = z.namelist()
            if not contents:
                raise ValueError("Empty MOJO package")
            if is_glm:
                # For GLM, just check it's not empty
                print(f"GLM MOJO contents: {contents}")
            else:
                # For non-GLM, check for standard files
                required = {'model.ini', 'domains'}
                if not required.issubset(contents):
                    missing = required - set(contents)
                    raise ValueError(f"Missing required files: {missing}")
    except zipfile.BadZipFile:
        raise ValueError("Not a valid ZIP file")

# Initialize H2O
h2o.init(strict_version_check=False)

# Prepare model directory
model_dir = os.path.abspath("model")
os.makedirs(model_dir, exist_ok=True)

# Load and prepare data
print("Loading training data...")
train_data = h2o.import_file("dga_dataset_train.csv")
train_data["label"] = train_data["label"].asfactor()

# Run AutoML
print("Starting AutoML training...")
aml = H2OAutoML(
    max_models=3,
    seed=42,
    exclude_algos=["StackedEnsemble"],
    nfolds=0,
    verbosity="info"
)
aml.train(x=["length", "entropy"], y="label", training_frame=train_data)

# Save the leader model
leader = aml.leader
is_glm = isinstance(leader, h2o.estimators.glm.H2OGeneralizedLinearEstimator)
print(f"\nLeader model: {leader.model_id} (type: {'GLM' if is_glm else 'Non-GLM'})")

# Save MOJO
print("\nSaving model as MOJO...")
final_zip = os.path.join(model_dir, "DGA_Leader.zip")
temp_dir = os.path.join(model_dir, "temp")
os.makedirs(temp_dir, exist_ok=True)

mojo_path = h2o.save_model(leader, path=temp_dir, force=True)
print(f"Model saved to: {mojo_path}")

# Handle different model types
try:
    if is_glm:
        handle_glm_mojo(mojo_path, final_zip)
    else:
        handle_standard_mojo(mojo_path, final_zip)
    
    # Verify the final package
    verify_mojo(final_zip, is_glm)
    print(f"✓ Verified MOJO package: {final_zip}")

except Exception as e:
    if os.path.exists(final_zip):
        os.remove(final_zip)
    raise RuntimeError(f"MOJO processing failed: {str(e)}")
finally:
    # Clean up temp files
    try:
        if os.path.isdir(mojo_path):
            shutil.rmtree(mojo_path)
        elif os.path.exists(mojo_path):
            os.remove(mojo_path)
    except Exception as e:
        print(f"Warning: Cleanup failed - {str(e)}")

print("\n✅ Training complete. Model saved to:", final_zip)
h2o.cluster().shutdown()