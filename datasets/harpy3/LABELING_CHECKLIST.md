# Labeling Checklist (Harpy 3)

### Classes
- **police**
- **military**
- **rental_truck**

### General Guidelines
- Box the **entire vehicle** — avoid partial boxes unless necessary.
- Ignore reflections or shadows unless they clearly depict the target vehicle.
- If multiple vehicles appear, label each one individually.
- Skip frames that are blurry or too dark to verify.
- Keep aspect ratio consistent; annotate at full image resolution.
- Mark uncertain or ambiguous examples as **ignore** (move to a separate folder).

### Quality Assurance
- Maintain roughly equal class balance (±20%).
- Perform **weekly QA reviews**:
  - Two annotators independently label 50 random images.
  - Compare results and log disagreements.
- Use **hard_negatives** (false-positive clips) for retraining — these improve reliability.

### Label File Format (YOLO)
Each label file (`.txt`) should contain one line per object:
