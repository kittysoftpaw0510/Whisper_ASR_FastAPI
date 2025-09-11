import os
import gcsfs

class GCSHelper:
    def __init__(self, cred_file: str):
        """Initialize with service account credential JSON file"""
        self.fs = gcsfs.GCSFileSystem(token=cred_file)

    def upload_file(self, local_path: str, gcs_path: str):
        """Upload a single file to GCS"""
        with open(local_path, "rb") as fsrc:
            with self.fs.open(gcs_path, "wb") as fdst:
                fdst.write(fsrc.read())
        print(f"Uploaded {local_path} -> gs://{gcs_path}")

    def download_file(self, gcs_path: str, local_path: str):
        """Download a single file from GCS"""
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        with self.fs.open(gcs_path, "rb") as fsrc:
            with open(local_path, "wb") as fdst:
                fdst.write(fsrc.read())
        print(f"Downloaded gs://{gcs_path} -> {local_path}")

    def upload_dir(self, local_dir: str, gcs_dir: str):
        """Upload all files from a local directory to GCS"""
        for root, _, files in os.walk(local_dir):
            for file in files:
                local_path = os.path.join(root, file)
                rel_path = os.path.relpath(local_path, local_dir)
                gcs_path = os.path.join(gcs_dir, rel_path).replace("\\", "/")
                self.upload_file(local_path, gcs_path)

    def download_dir(self, gcs_dir: str, local_dir: str):
        """Download all files from a GCS 'directory' (prefix) to local"""
        os.makedirs(local_dir, exist_ok=True)
        files = self.fs.ls(gcs_dir)

        for gcs_file in files:
            if gcs_file.endswith("/"):  # Skip directory markers
                continue
            rel_path = gcs_file.replace(gcs_dir, "", 1)
            local_path = os.path.join(local_dir, rel_path)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            self.download_file(gcs_file, local_path)

if __name__ == "__main__":
    cred_file = "credential/shobdokutir-private-114ad559f2eb.json"
    gcs = GCSHelper(cred_file)

    # Upload file
    gcs.upload_file("local.txt", "my-bucket/test/local.txt")

    # Download file
    gcs.download_file("my-bucket/test/local.txt", "downloaded.txt")

    # Upload directory
    gcs.upload_dir("./my_local_folder", "my-bucket/data")

    # Download directory
    gcs.download_dir("my-bucket/data/", "./downloaded_data")
    