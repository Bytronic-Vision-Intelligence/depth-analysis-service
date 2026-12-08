from .base_functions.state import State
from .analysis_state import AnalysisState
from dependencies.image_functions import Image, decode_image_text
from dependencies.feature_functions import parse_depth_counts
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

        depth_counts = self._depth_counts()
        capture = getattr(self.my_state_machine, "raw_capture", None)
        if capture is not None:
            capture.save(image_decoded, self.message.get("message_id") or getattr(self.my_state_machine, "message_id", None),
                         self.message.get("depth_counts"))
        if depth_counts is False:
            report(self.my_state_machine, "bad depth_counts")
            self._return_idle()
            return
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
            AnalysisState(self.my_state_machine, depth_image, image_object.spike_mask, depth_counts)
        )

    def _depth_counts(self):
        '''the scale for this image: the camera's own when the message carries one, else the
        configured one (None = the image is in mm); False when the message's scale is unusable'''
        sent = self.message.get("depth_counts")
        configured = getattr(self.my_state_machine, "depth_counts", None)
        if sent is None:
            return configured
        try:
            sent = parse_depth_counts(sent)
        except ValueError as error:
            warning("Image %s skipped: %s", self.message.get("message_id"), error)
            return False
        if configured is not None and configured != sent:
            warning("Image %s carries depth_counts %s; using it instead of the configured %s",
                    self.message.get("message_id"), sent, configured)
        return sent

    def _check_region(self, image):
        '''camera_format new only: warns when the image is smaller than the region of interest,
        which would silently crop less'''
        left, top, right, bottom = self.my_state_machine.region_of_interest
        if image.shape[0] < bottom or image.shape[1] < right:
            warning("Region of interest %s is outside the %dx%d image", [left, top, right, bottom], image.shape[1], image.shape[0])
