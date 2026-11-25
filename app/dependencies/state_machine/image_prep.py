from .base_functions.state import State
from .analysis_state import AnalysisState
from dependencies.image_functions import Image, decode_image_text
from dependencies.cycle_timing import mark, report
from logging import info, warning
from numpy import ndarray
class ImagePrepState(State):
    ''''''
    def __init__(self, state_machine,message, state_id = "Image Prep State"):
        super().__init__(state_machine, state_id)
        self.message = message

    def tick(self):
        '''prepares the image for analysis, creating the iamge object as it does'''

        image = self.message.get("image")
        # camera-service-new images arrive as arrays already, the legacy ones as encoded text or bytes
        image_decoded = image if isinstance(image, ndarray) else decode_image_text(image)
        mark(self.my_state_machine, "decode")
        if image_decoded.min() == image_decoded.max():
            report(self.my_state_machine, "single-value image")
            self._return_idle()
            info("Info : image is a single value, nothing to analyse")
            return

        depth_counts = getattr(self.my_state_machine, "depth_counts", None)
        if getattr(self.my_state_machine, "camera_format", "legacy") == "new":
            self._check_region(image_decoded)   # the new camera's frame size is set in its own config
        image_object = Image(
            image_decoded,
            self.my_state_machine.region_of_interest,
            depth_counts["mm_per_count"] if depth_counts else 1.0
        )
        mark(self.my_state_machine, "crop+spikes")
        depth_image = image_object.cropped_image
        depth_image_dimentions = len(depth_image.shape)
        if depth_image_dimentions >= 3:
            depth_image = depth_image[:,:,0]

        self.my_state_machine.change_state(
            AnalysisState(self.my_state_machine, depth_image, image_object.spike_mask)
        )

    def _check_region(self, image):
        '''camera_format new only: warns when the image is smaller than the region of interest,
        which would silently crop less'''
        left, top, right, bottom = self.my_state_machine.region_of_interest
        if image.shape[0] < bottom or image.shape[1] < right:
            warning("Region of interest %s is outside the %dx%d image", [left, top, right, bottom], image.shape[1], image.shape[0])
