"""Diameter rank and placement keys shared by vision and motion planning."""

# Ordered by decreasing measured diameter.
SORT_SIZES = {
    'large': ('最大', '1', (70, 80, 255)),
    'medium': ('较大', '2', (45, 165, 255)),
    'small': ('偏大', '3', (40, 235, 240)),
    'slightly_small': ('偏小', '4', (90, 240, 75)),
    'rather_small': ('较小', '5', (255, 225, 65)),
    'smallest': ('最小', '6', (248, 110, 232)),
}
