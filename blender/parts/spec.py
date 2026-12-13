"""Hard points shared by every part. Metres; see kit/curves.py for axes.

Dimensions follow the published 2022 F1 technical regulations (the rules the
2022-2025 cars were built to) and photographs of cars from that era.
"""
REF = 0.040                 # reference plane above ground
WHEELBASE = 3.600
Y_REAR = WHEELBASE

# tyres (305/405 tread, 720 mm diameter, 18 inch rims)
TYRE_R = 0.360
AXLE_Z = 0.3555             # loaded radius: the contact patch is slightly flattened
# disc is the centre plane of the brake disc, which the caliper straddles
FRONT = dict(x=0.8225, half=0.1775, tread=0.1525, y=0.0, disc=0.718)
REAR = dict(x=0.7725, half=0.2275, tread=0.2025, y=WHEELBASE, disc=0.619)

# cockpit
Y_HALO_FRONT = 0.935
Y_COCKPIT = (1.055, 1.915)  # front and rear of the opening
Y_HOOP = 1.955              # airbox lip

Y_NOSE = -1.215             # nose tip
Y_TAIL = 3.700              # end of the engine cover
