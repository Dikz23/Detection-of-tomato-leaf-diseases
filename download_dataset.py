from roboflow import Roboflow

rf = Roboflow(api_key="nQEcXojBfG15DkCKVCAO")
project = rf.workspace("tomato-leaf-diseases-0n4pp").project("tomato-n9beu")
version = project.version(4)
dataset = version.download("voc")

print("Dataset berhasil diunduh ke:", dataset.location)