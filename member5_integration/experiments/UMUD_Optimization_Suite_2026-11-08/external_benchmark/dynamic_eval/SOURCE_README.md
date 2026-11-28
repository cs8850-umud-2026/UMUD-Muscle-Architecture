## UMUD benchmark GM architecture calf raise dataset

Version: 0.2.0 
Last edited: 29.10.2025

### Analysis methodology
The video frames were manually analysed using a custom Matlab script. For this, The fascicles and pennation angles were drawn until the aponeurosis intersections. The resulting value represented the final estimate for the fascicle length and pennation angle. This methodology was kept constant between all three expert raters. Only every second frame whas analysed, beginning with frame 0. Every other frame was interpolated as the mean between two subsequent manual analysis frames. The fascicles are scaled to represent milimeters.

### Dataset description
The UMUD benchmark dynamic architecture dataset contains 769 architectural images. 168 from the muscle belly of the gastrocnemius medialis during a calf raise exercise,
601 from the TA during dorsiflexion movements. The videos were acquired using two Telemed ultrasound devices. The video was acquired in two healthy males. 
Both, the single frames as well as the video is contained in the dataset. 
This dataset can be used to test analysis algorithms evaluating dynamic muscle behaviour.
Note that the depth of the tibilias video is 35mm. 

### Dataset links
While the gastrocnemius medialis video was taken from Ritsche et al. 2024 UMB, the tibialis anterior video was taken from Verheul & Jeo 2022 IEE Trans Biomed Eng. 
The manual analysis was taken from Van der Zee et al. 2025 Plos One.