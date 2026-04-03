import os

ref_name_file = "ref_name.pkl"
ref_embed_file = "ref_embed.pkl"


if os.path.exists(ref_name_file):
    os.remove(ref_name_file)
    print(f"{ref_name_file} has been deleted.")
else:
    print(f"{ref_name_file} not found.")

if os.path.exists(ref_embed_file):
    os.remove(ref_embed_file)
    print(f"{ref_embed_file} has been deleted.")
else:
    print(f"{ref_embed_file} not found.")
