"""Single-image shape baseline. Requires numpy, scipy, Pillow, matplotlib.
Run: python3 first_mask.py --number 16 --difficulty Easy
Or: python3 first_mask.py photo.png [--ground-truth mask.png]
Fits a circular boundary to grayscale edges; ground truth is used only for scoring.
"""
import argparse,json,os,tempfile,io,zipfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "sphere-mask-matplotlib"))
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel, map_coordinates
from scipy.optimize import differential_evolution
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Change these defaults, or use command-line options such as --number 20.
DEFAULT_NUMBER = 16
DEFAULT_DIFFICULTY = "Easy"
SCRIPT_DIR = Path(__file__).resolve().parent      # task1_segmentation/
PROJECT_DIR = SCRIPT_DIR.parent                     # repository folder
# Dataset_25 (folder, or ZIP) beside this script, in the repository folder, or one level above it.
_DATASET_CHOICES = [d / n for d in (SCRIPT_DIR, PROJECT_DIR, PROJECT_DIR.parent) for n in ("Dataset_25", "Dataset_25.zip")]
DEFAULT_DATASET = next((c for c in _DATASET_CHOICES if c.exists()), PROJECT_DIR / "Dataset_25")

p = argparse.ArgumentParser(description="Generate a sphere mask from a dataset image or your own photo.")
p.add_argument("image", nargs="?", help="Optional path to your own photo; otherwise use the dataset.")
p.add_argument("--number", type=int, default=DEFAULT_NUMBER, help="Dataset image number (default: 16).")
p.add_argument("--difficulty", type=str.capitalize, choices=["Easy", "Medium", "Hard"], default=DEFAULT_DIFFICULTY)
p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Dataset_25 folder or ZIP (default: found in the repository folder or one level up).")
p.add_argument("--output-dir", type=Path, help="Optional results folder.")
p.add_argument("--ground-truth", help="Optional reference mask for your own photo.")
a = p.parse_args()
image_bytes = None
reference_bytes = None
if a.image is None:
    if a.number < 0:
        p.error("Image number must be non-negative.")
    filename = f"{a.number:06d}.png"
    a.dataset = a.dataset.expanduser()
    if a.dataset.suffix.lower() == ".zip":
        if not a.dataset.is_file():
            p.error(f"Dataset ZIP not found: {a.dataset}")
        try:
            with zipfile.ZipFile(a.dataset) as archive:
                prefix = "Dataset_25/" if "Dataset_25/Easy/images/000016.png" in archive.namelist() else ""
                image_member = f"{prefix}{a.difficulty}/images/{filename}"
                image_bytes = archive.read(image_member)
                a.image = f"{a.dataset}!/{image_member}"
                if a.ground_truth is None:
                    mask_member = f"{prefix}{a.difficulty}/masks/{filename}"
                    reference_bytes = archive.read(mask_member)
                    a.ground_truth = f"{a.dataset}!/{mask_member}"
        except (zipfile.BadZipFile, KeyError) as exc:
            p.error(f"Cannot read selected image/mask from ZIP: {exc}")
    else:
        a.image = a.dataset / a.difficulty / "images" / filename
        if a.ground_truth is None:
            a.ground_truth = a.dataset / a.difficulty / "masks" / filename
    result_name = f"{a.difficulty}_{a.number:06d}"
else:
    a.image = Path(a.image).expanduser()
    result_name = a.image.stem
if image_bytes is None and not Path(a.image).is_file():
    p.error(f"Image not found: {a.image}. Choose a number that exists in the dataset.")
if a.ground_truth and reference_bytes is None and not Path(a.ground_truth).is_file():
    p.error(f"Reference mask not found: {a.ground_truth}")
if a.output_dir is None:
    a.output_dir = PROJECT_DIR / "results" / result_name
print(f"Image: {a.image}")
print(f"Saving results to: {a.output_dir}")
out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
im=Image.open(io.BytesIO(image_bytes) if image_bytes is not None else a.image).convert('RGB');w,h=im.size
scale=min(1,640/w);small=im.resize((round(w*scale),round(h*scale)))
gray=np.asarray(small.convert('L'),dtype=float)/255
blur=gaussian_filter(gray,1.5)
gy=sobel(blur,axis=0)/8;gx=sobel(blur,axis=1)/8
sh,sw=gray.shape
t=np.linspace(0,2*np.pi,720,endpoint=False);ct=np.cos(t);st=np.sin(t)
# Broad priors: one large, fully visible sphere, away from the image borders.
# No ground-truth data is accessed during detection.
def score(v):
 x,y,r=v
 if x-r<0 or x+r>=sw or y-r<0 or y+r>=sh:return 1
 coords=np.array([y+r*st,x+r*ct])
 dx=map_coordinates(gx,coords,order=1);dy=map_coordinates(gy,coords,order=1)
 radial=np.abs(dx*ct+dy*st)
 # Cap isolated strong edges so broad boundary support matters.
 return -np.minimum(radial,0.06).mean()
fit=differential_evolution(score,[(.2*sw,.8*sw),(.2*sh,.8*sh),(.18*sh,.49*sh)],seed=7,popsize=25,maxiter=180,tol=1e-7)
cx,cy,r=fit.x/scale
Y,X=np.ogrid[:h,:w];mask=(X-cx)**2+(Y-cy)**2<=r*r
Image.fromarray(mask.astype('uint8')*255).save(out/'predicted_mask.png')
im.save(out/'input.png')
metrics={'method':'grayscale radial-edge circle fit','centre_pixels':[float(cx),float(cy)],'radius_pixels':float(r),'assumptions':'One large, fully visible sphere; circular projected outline; fixed broad search bounds.'}
fig,axes=plt.subplots(1,3,figsize=(15,4.2),layout='constrained')
axes[0].imshow(im);axes[0].set_title('Input image')
axes[1].imshow(mask,cmap='gray',vmin=0,vmax=1);axes[1].set_title('Predicted binary mask')
axes[2].imshow(im);axes[2].contour(mask,levels=[.5],colors=['#ff4433'],linewidths=1.8)
if a.ground_truth:
 gt=np.asarray(Image.open(io.BytesIO(reference_bytes) if reference_bytes is not None else a.ground_truth).convert('L'))>127
 if gt.shape!=mask.shape:raise ValueError('Ground-truth dimensions differ')
 iou=np.logical_and(mask,gt).sum()/np.logical_or(mask,gt).sum()
 dice=2*np.logical_and(mask,gt).sum()/(mask.sum()+gt.sum())
 metrics.update(iou=float(iou),dice=float(dice))
 axes[2].contour(gt,levels=[.5],colors=['#00ff99'],linewidths=1.2)
 axes[2].set_title(f'Red: prediction | Green: reference\nIoU: {iou:.3f}')
else:axes[2].set_title('Predicted boundary')
for ax in axes:ax.axis('off')
fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(json.dumps(metrics,indent=2))
