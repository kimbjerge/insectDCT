# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 18:17:02 2026

@author: Kim Bjerge
"""

#import os
import csv
import argparse
from pathlib import Path
from datetime import datetime
#from collections import defaultdict

import cv2
import numpy as np
from PIL import Image #, ExifTags
from PIL.ExifTags import TAGS

from ultralytics.models.sam import SAM3SemanticPredictor

# ============================================================
# 1. CONFIGURATION
# ============================================================

# Folder containing the images to analyse.
INPUT_FOLDER = Path(r"./images") # See args

# Folder where results will be saved.
OUTPUT_FOLDER = Path(r"./flowerSAM3HSV")

MASK_FOLDER = OUTPUT_FOLDER / "mask_visualizations"
HSV_FOLDER = OUTPUT_FOLDER / "hsv_visualizations"

OUT_CSV_FILENAME = "flower_analysis.csv" # See args

# SAM3 model path.
MODEL_PATH = "sam3.pt" # See args

# Text prompt passed to SAM3.
FLOWER_PROMPT = "flower" # See args

# Number of images to skip
SKIP_IMAGES = 1 # See args

# SAM3 confidence threshold.
SAM_CONFIDENCE = 0.3 # See args

# Minimum fraction of pixels in a SAM3 mask that must match
# the HSV colour mask for the detection to be accepted.
#MIN_COLOUR_FRACTION = 0.08
MIN_COLOUR_FRACTION = 0.90 # See args

# False:
#   HSV is used only to validate detections.
#   The original SAM3 mask is retained.
#
# True:
#   The final mask is restricted to pixels matching the HSV mask.
#   This can reduce the measured flower area.
REFINE_MASKS = False

# Save individual HSV visualisations.
SAVE_HSV_VISUALIZATIONS = False

# Save images with the final accepted masks.
SAVE_MASK_VISUALIZATIONS = True # See args

# Supported image extensions.
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

# ============================================================
# 3. FIND IMAGES
# ============================================================

def find_images(folder):
    """
    Recursively find all supported image files.
    """

    image_paths = []

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(path)

    return sorted(image_paths)


# ============================================================
# 4. GET IMAGE TIMESTAMP FROM EXIF
# ============================================================
# Return datetime based on file exifdata
def getFrameTime(image_filename): 

    # open the image
    image = Image.open(image_filename)
     
    # extracting the exif metadata
    exifdata = image.getexif()
    
    dateTimeStr = datetime.now().strftime('%Y%m%d%H%M%S') # Current time YYYYMMDDHHMMSS
    
    # looping through all the tags present in exifdata
    for tagid in exifdata:
        # getting the tag name instead of tag id
        tagname = TAGS.get(tagid, tagid)
        if tagname == "DateTime": # Check tag date time
            # passing the tagid to get its respective value
            value = exifdata.get(tagid)
            # printing the final result
            #print(f"{tagname:25}: {value}")
            
            # reformat time stamp to "YYYYMMDDHHMMSS"
            timestamp = value.replace(':', '')
            dateTimeStr = timestamp.replace(' ', '')
       
    # close the image
    image.close()
    
    image_time = datetime.strptime(dateTimeStr, "%Y%m%d%H%M%S")

    return image_time, dateTimeStr

"""
def getFrameTime(image_path):
    Extract the image timestamp from EXIF metadata.

    Returns an empty string if no timestamp is available.

    try:
        image = Image.open(image_path)

        exif_data = image.getexif()

        if not exif_data:
            return ""

        exif = {
            ExifTags.TAGS.get(tag, tag): value
            for tag, value in exif_data.items()
        }

        timestamp = (
            exif.get("DateTimeOriginal")
            or exif.get("DateTime")
            or exif.get("DateTimeDigitized")
        )

        if timestamp:
            return str(timestamp)

    except Exception as error:
        print(f"Could not read EXIF timestamp from {image_path}: {error}")

    return ""
"""

# ============================================================
# 5. CREATE HSV COLOUR MASK
# ============================================================

def create_flower_hsv_mask(image):
    """
    Create a binary mask containing pixels that may belong to
    white, yellow, pink or red flowers.

    OpenCV HSV ranges:
        H: 0-179
        S: 0-255
        V: 0-255

    These are initial thresholds and should be tuned using
    representative images from the camera system.
    """

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --------------------------------------------------------
    # WHITE
    # --------------------------------------------------------
    # White flowers generally have low saturation and
    # relatively high brightness.
    white_lower = np.array([0, 0, 150])
    white_upper = np.array([179, 70, 255])

    white_mask = cv2.inRange(
        hsv,
        white_lower,
        white_upper
    )

    # --------------------------------------------------------
    # YELLOW / ORANGE
    # --------------------------------------------------------
    # Yellow and orange
    yellow_orange_lower = np.array([5, 60, 100])
    yellow_orange_upper = np.array([40, 255, 255])

    #yellow_lower = np.array([15, 60, 100])
    #yellow_upper = np.array([40, 255, 255])

    yellow_mask = cv2.inRange(
        hsv,
        yellow_orange_lower,
        yellow_orange_upper
    )

    # --------------------------------------------------------
    # RED / PINK
    # --------------------------------------------------------
    # Red wraps around the HSV hue boundary, so two ranges
    # are required.
    red_lower_1 = np.array([0, 35, 80])
    red_upper_1 = np.array([10, 255, 255])

    red_lower_2 = np.array([140, 35, 80])
    red_upper_2 = np.array([179, 255, 255])

    red_mask_1 = cv2.inRange(
        hsv,
        red_lower_1,
        red_upper_1
    )

    red_mask_2 = cv2.inRange(
        hsv,
        red_lower_2,
        red_upper_2
    )

    red_mask = cv2.bitwise_or(
        red_mask_1,
        red_mask_2
    )

    # --------------------------------------------------------
    # COMBINE COLOUR MASKS
    # --------------------------------------------------------

    combined_mask = cv2.bitwise_or(
        white_mask,
        yellow_mask
    )

    combined_mask = cv2.bitwise_or(
        combined_mask,
        red_mask
    )

    return combined_mask


# ============================================================
# 6. SAVE HSV VISUALISATION
# ============================================================

def save_hsv_visualization(image, hsv_mask, output_path):
    """
    Save an image showing only the pixels selected by the HSV mask.
    """

    visualisation = np.zeros_like(image)

    visualisation[hsv_mask > 0] = image[hsv_mask > 0]

    cv2.imwrite(
        str(output_path),
        visualisation
    )


# ============================================================
# 7. FILTER SAM3 MASKS USING HSV
# ============================================================

def filter_sam_masks_by_hsv(
    image,
    sam_masks,
    min_colour_fraction=MIN_COLOUR_FRACTION,
    refine_masks=REFINE_MASKS
):
    """
    Validate each SAM3 mask against the HSV colour mask.

    For each SAM3 detection:
        1. Calculate the number of pixels in the SAM3 mask.
        2. Calculate how many of those pixels match the HSV mask.
        3. Calculate the colour fraction.
        4. Accept or reject the detection based on the threshold.

    If refine_masks=True, the final mask is restricted to HSV
    matching pixels.

    If refine_masks=False, the original SAM3 mask is retained.

    Returns:
        filtered_masks:
            Accepted masks.

        colour_fractions:
            HSV matching fraction for each accepted mask.

        accepted_indices:
            Original SAM3 detection indices for accepted masks.

        hsv_mask:
            Combined HSV mask.
    """

    hsv_mask = create_flower_hsv_mask(image)

    image_height, image_width = image.shape[:2]

    filtered_masks = []
    colour_fractions = []
    accepted_indices = []

    if sam_masks is None or len(sam_masks) == 0:
        return (
            filtered_masks,
            colour_fractions,
            accepted_indices,
            hsv_mask
        )

    for index, sam_mask in enumerate(sam_masks):

        sam_mask = np.asarray(sam_mask).astype(bool)

        # Resize mask if necessary.
        if sam_mask.shape != (image_height, image_width):

            sam_mask = cv2.resize(
                sam_mask.astype(np.uint8),
                (image_width, image_height),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

        sam_area = np.count_nonzero(sam_mask)

        if sam_area == 0:
            continue

        # HSV pixels inside the SAM3 mask.
        matching_pixels = (
            sam_mask & (hsv_mask > 0)
        )

        matching_area = np.count_nonzero(matching_pixels)

        colour_fraction = matching_area / sam_area

        # Accept or reject the detection.
        if colour_fraction >= min_colour_fraction:

            if refine_masks:
                final_mask = matching_pixels
            else:
                final_mask = sam_mask

            # Avoid retaining empty masks.
            if np.count_nonzero(final_mask) == 0:
                continue

            filtered_masks.append(final_mask)

            colour_fractions.append(
                float(colour_fraction)
            )

            accepted_indices.append(index)

    return (
        filtered_masks,
        colour_fractions,
        accepted_indices,
        hsv_mask
    )


# ============================================================
# 8. CREATE MASK VISUALISATION
# ============================================================

def create_mask_visualization(image, masks, output_path):
    """
    Create an overlay showing accepted flower masks.

    Each detected flower receives a different colour.
    """

    visualisation = image.copy()

    if masks is None or len(masks) == 0:
        cv2.imwrite(
            str(output_path),
            visualisation
        )
        return

    rng = np.random.default_rng(42)
    
    # ---------------------------------------------------------
    # Generate visually distinct colours
    #
    # HSV gives reasonably separated colours.
    # ---------------------------------------------------------
    
    number_of_masks = len(masks)
    
    colors = []
    for i in range(number_of_masks):

        hue = int(
            179 * i / max(number_of_masks, 1)
        )

        hsv_color = np.uint8(
            [[[hue, 220, 255]]]
        )

        bgr_color = cv2.cvtColor(
            hsv_color,
            cv2.COLOR_HSV2BGR
        )[0, 0]

        colors.append(
            tuple(int(x) for x in bgr_color)
        )

    # ---------------------------------------------------------
    # Draw each mask
    # ---------------------------------------------------------
    for index, mask in enumerate(masks):

        color = colors[index]
        
        # Boolean mask -> uint8
        mask_uint8 = (
            mask.astype(np.uint8) * 255
        )
        
        colour = rng.integers(
            low=50,
            high=255,
            size=3
        ).tolist()

        mask_bool = np.asarray(mask).astype(bool)

        # Create a coloured overlay.
        overlay = np.zeros_like(image)

        overlay[mask_bool] = colour

        visualisation = cv2.addWeighted(
            visualisation,
            1.0,
            overlay,
            0.25, # 0.45
            0
        )

        # Draw contours.
        contours, _ = cv2.findContours(
            mask_bool.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            visualisation,
            contours,
            -1,
            (0,0,0), # colour, black
            2
        )

        """

        # Add detection number.
        if contours:

            largest_contour = max(
                contours,
                key=cv2.contourArea
            )

            moments = cv2.moments(largest_contour)

            if moments["m00"] > 0:

                cx = int(
                    moments["m10"] / moments["m00"]
                )

                cy = int(
                    moments["m01"] / moments["m00"]
                )

                cv2.putText(
                    visualisation,
                    str(index + 1),
                    (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0), # Read
                    2
                )
        """

        # -----------------------------------------------------
        # Flower number
        # -----------------------------------------------------
        if contours:

            moments = cv2.moments(
                mask_uint8
            )

            if moments["m00"] != 0:

                cx = int(
                    moments["m10"] /
                    moments["m00"]
                )

                cy = int(
                    moments["m01"] /
                    moments["m00"]
                )

                label = str(index + 1)

                # Text size
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = max(
                    0.5,
                    min(image.shape[:2]) / 1200
                )

                thickness = max(
                    1,
                    int(font_scale * 2)
                )

                text_size, baseline = cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    thickness
                )

                text_width, text_height = text_size

                # -------------------------------------------------
                # Background rectangle for readability
                # -------------------------------------------------
                x1 = cx - text_width // 2 - 4
                y1 = cy - text_height - 6

                x2 = cx + text_width // 2 + 4
                y2 = cy + baseline + 4

                cv2.rectangle(
                    visualisation,
                    (x1, y1),
                    (x2, y2),
                    color,
                    thickness=-1
                )

                # -------------------------------------------------
                # Draw number
                # -------------------------------------------------
                cv2.putText(
                    visualisation,
                    label,
                    (
                        cx - text_width // 2,
                        cy
                    ),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                    cv2.LINE_AA
                )
            
    cv2.imwrite(
        str(output_path),
        visualisation
    )


# ============================================================
# 9. ANALYSE ONE IMAGE
# ============================================================

def analyse_image(predictor, image_path):
    """
    Run SAM3 and HSV filtering on one image.

    Returns a dictionary containing image-level metrics.
    """

    print(f"\nProcessing: {image_path.name}")

    # --------------------------------------------------------
    # READ IMAGE
    # --------------------------------------------------------

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read image: {image_path}")
        return None

    image_height, image_width = image.shape[:2]

    # --------------------------------------------------------
    # RUN SAM3
    # --------------------------------------------------------

    try:

        predictor.set_image(image)

        results = predictor(
            text=[FLOWER_PROMPT]
        )

    except Exception as error:

        print(f"SAM3 prediction failed for {image_path}: {error}")
        return None

    if not results:

        sam_masks = []
        sam_confidences = np.array([], dtype=float)

    else:

        result = results[0]

        # Extract masks.
        if result.masks is not None:

            sam_masks = (
                result.masks.data
                .cpu()
                .numpy()
            )

        else:
            sam_masks = []

        # Extract confidence scores.
        if result.boxes is not None:

            sam_confidences = (
                result.boxes.conf
                .cpu()
                .numpy()
            )

        else:
            sam_confidences = np.array([], dtype=float)

    initial_detection_count = len(sam_masks)

    # --------------------------------------------------------
    # APPLY HSV FILTERING
    # --------------------------------------------------------

    (
        masks,
        colour_fractions,
        accepted_indices,
        hsv_mask
    ) = filter_sam_masks_by_hsv(
        image=image,
        sam_masks=sam_masks,
        min_colour_fraction=MIN_COLOUR_FRACTION,
        refine_masks=REFINE_MASKS
    )

    number_of_flowers = len(masks)

    print(
        f"SAM3 detections: {initial_detection_count}"
    )

    print(
        f"Accepted after HSV filtering: {number_of_flowers}"
    )

    # --------------------------------------------------------
    # FILTER CONFIDENCE SCORES
    # --------------------------------------------------------

    # SAM3 mask and box ordering is expected to correspond.
    # Check this assumption for the installed SAM3 version.
    if len(sam_confidences) == initial_detection_count:

        filtered_confidences = [
            float(sam_confidences[index])
            for index in accepted_indices
        ]

    else:

        print(
            "Warning: SAM3 confidence count does not match "
            "mask count. Confidence metrics will be unavailable."
        )

        filtered_confidences = []

    # --------------------------------------------------------
    # CALCULATE IMAGE-LEVEL METRICS
    # --------------------------------------------------------

    flower_areas = [
        int(np.count_nonzero(mask))
        for mask in masks
    ]

    if flower_areas:

        total_flower_area = int(
            sum(flower_areas)
        )

        mean_flower_area = float(
            np.mean(flower_areas)
        )

        min_flower_area = int(
            np.min(flower_areas)
        )

        max_flower_area = int(
            np.max(flower_areas)
        )

        # Union area avoids counting overlapping masks twice.
        union_mask = np.zeros(
            (image_height, image_width),
            dtype=bool
        )

        for mask in masks:
            union_mask |= mask

        total_union_area = int(
            np.count_nonzero(union_mask)
        )

        union_area_percentage = (
            total_union_area /
            (image_height * image_width)
        ) * 100

        mean_colour_fraction = float(
            np.mean(colour_fractions)
        )

        if filtered_confidences:

            mean_confidence = float(
                np.mean(filtered_confidences)
            )

        else:
            mean_confidence = np.nan

    else:

        total_flower_area = 0
        mean_flower_area = 0.0
        min_flower_area = 0
        max_flower_area = 0
        total_union_area = 0
        union_area_percentage = 0.0
        mean_colour_fraction = 0.0
        mean_confidence = np.nan

    # --------------------------------------------------------
    # SAVE VISUALISATIONS
    # --------------------------------------------------------

    image_stem = image_path.stem

    if SAVE_MASK_VISUALIZATIONS:

        mask_output_path = (
            MASK_FOLDER /
            f"{image_stem}_masks.jpg"
        )

        create_mask_visualization(
            image,
            masks,
            mask_output_path
        )

    if SAVE_HSV_VISUALIZATIONS:

        hsv_output_path = (
            HSV_FOLDER /
            f"{image_stem}_hsv.jpg"
        )

        save_hsv_visualization(
            image,
            hsv_mask,
            hsv_output_path
        )

    # --------------------------------------------------------
    # RETURN IMAGE METRICS
    # --------------------------------------------------------
    frame_time, dateTimeStr = getFrameTime(str(image_path))
    timestamp_year_str = frame_time.strftime("%Y")
    timestamp_date_str = frame_time.strftime("%Y%m%d")
    timestamp_time_str = frame_time.strftime("%H%M%S")
    
    return {
        #"timestamp": getFrameTime(image_path),
        "year": timestamp_year_str,
        "date": timestamp_date_str,
        "time": timestamp_time_str,
        "image": image_path.name,
        "image_path": str(image_path),

        "image_width": image_width,
        "image_height": image_height,

        "min_flower_area": min_flower_area,
        "max_flower_area": max_flower_area,
        "mean_flower_area": mean_flower_area,

        "total_flower_area": total_flower_area,
        "union_flower_area": total_union_area,

        "sam3_detections": initial_detection_count,
        "number_of_flowers": number_of_flowers,

        "flower_percentage": union_area_percentage,

        "sam3_conf_threshold" : SAM_CONFIDENCE,
        "mean_confidence": mean_confidence,
        
        "min_colour_fraction": MIN_COLOUR_FRACTION,
        "mean_colour_fraction": mean_colour_fraction
    }


# ============================================================
# 10. PROCESS ALL IMAGES
# ============================================================

def main(predictor):

    image_paths = find_images(INPUT_FOLDER)

    print(
        f"Found {len(image_paths)} images."
    )

    if not image_paths:

        print("No images found.")
        return

    results = []

    for index, image_path in enumerate(image_paths):
        
        count = index + 1
        if (count % SKIP_IMAGES == 0): # Analyse every skip images (Skip == 1) every

            print(
                f"\nImage {index + 1}/{len(image_paths)}"
            )
    
            result = analyse_image(predictor, image_path)
    
            if result is not None:
                results.append(result)

    # --------------------------------------------------------
    # SAVE RESULTS TO CSV
    # --------------------------------------------------------

    if results:

        csv_path = OUT_CSV_FILENAME

        fieldnames = list(results[0].keys())

        with open(
            csv_path,
            mode="w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(results)

        print("\n===================================")
        print("PROCESSING COMPLETED")
        print("===================================")

        print(f"Images processed: {len(results)}")
        print(f"CSV saved to: {csv_path}")

        total_detections = sum(
            row["number_of_flowers"]
            for row in results
        )

        print(
            f"Total accepted flower detections: {total_detections}"
        )

    else:

        print("No images were successfully processed.")


# ============================================================
# 11. RUN
# ============================================================

if __name__ == "__main__":
    
    
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        #default="./flowerImages",        
        help="Directory containing images"
    )

    parser.add_argument(
        "--output",
        default="flower_analysis.csv",
        help="Output CSV filename"
    )
    
    parser.add_argument(
        "--mask-output",
        default="flower_masks",
        help="Output directory for masks"
    )
     
    parser.add_argument(
        "--skip",
        type=int,
        default=1, # 60
        help="Skip number of images" # When sampled each 1 minute then analyse an image each hour (skip=60)
    )

    parser.add_argument(
        "--model",
        default="sam3.pt",
        help="SAM 3 model"
    )

    parser.add_argument(
        "--prompt",
        default="flower",
        help="SAM 3 text prompt"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.3,
        help="SAM 3 confidence threshold"
    )
    
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.90,
        help="SAM3 mask that must match the HSV colours for the detection to be accepted"
    )
 
    args = parser.parse_args()
    
    print(args)
    
    INPUT_FOLDER = Path(args.input)

    MASK_FOLDER = OUTPUT_FOLDER / "mask_visualizations"
    HSV_FOLDER = OUTPUT_FOLDER / "hsv_visualizations"
    
    if args.mask_output == "":
        SAVE_MASK_VISUALIZATIONS = False
    else:
        SAVE_MASK_VISUALIZATIONS = True
        MASK_FOLDER = OUTPUT_FOLDER / args.mask_output

    # Create output folders.
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    if SAVE_MASK_VISUALIZATIONS:
        MASK_FOLDER.mkdir(parents=True, exist_ok=True)
    if SAVE_HSV_VISUALIZATIONS:
        HSV_FOLDER.mkdir(parents=True, exist_ok=True)
    
    if '.csv' in args.output:
        OUT_CSV_FILENAME = OUTPUT_FOLDER / args.output
    else:
        inputSplit = str(args.input).split('/')
        fileName = inputSplit[-3] + '-' + inputSplit[-2] + '.csv'
        OUT_CSV_FILENAME = Path(args.output + '-' + fileName)
        
    print("Output CSV", str(OUT_CSV_FILENAME))

    MODEL_PATH = args.model
    FLOWER_PROMPT = args.prompt
    SAM_CONFIDENCE = args.conf
    MIN_COLOUR_FRACTION = args.fraction
    SKIP_IMAGES = args.skip
    
    # ============================================================
    # 2. INITIALISE SAM3
    # ============================================================

    overrides = {
        "conf": SAM_CONFIDENCE,
        "task": "segment",
        "mode": "predict",
        "model": MODEL_PATH,
    }

    predictor = SAM3SemanticPredictor(overrides=overrides)
    
    main(predictor)
