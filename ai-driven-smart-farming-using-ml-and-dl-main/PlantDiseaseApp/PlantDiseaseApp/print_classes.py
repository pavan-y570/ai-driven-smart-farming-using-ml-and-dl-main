# print_classes.py
import os, json
root = r"D:\PlantDiseaseApp\PlantVillage"   # update if your dataset path differs
if not os.path.exists(root):
    print("Dataset folder not found:", root)
else:
    classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    print("Found", len(classes), "classes.")
    for i,c in enumerate(classes):
        print(i, c)
    # Save to file for copy/paste into app sidebar:
    with open("class_order.txt","w",encoding="utf8") as f:
        f.write(",".join(classes))
    print("\nSaved comma-separated list to class_order.txt")

