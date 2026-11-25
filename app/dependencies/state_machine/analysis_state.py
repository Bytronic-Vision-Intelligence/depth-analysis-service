from .base_functions.state import State
from .publish_state import PublishState
from dependencies.cycle_timing import mark, report

class AnalysisState(State):
    ''''''
    def __init__(self, state_machine,image, glare_mask = None, depth_counts = None, state_id = "Analysis State"):
        super().__init__(state_machine, state_id)
        self.image = image
        self.glare_mask = glare_mask
        # the scale this image is measured with (None = the configured one)
        self.depth_counts = depth_counts
        # built once by the state machine at start-up, from the checked config
        self.extractor = state_machine.extractor
    def tick(self):
        ''''''
        image_details = self.extractor.get_subject_details(
            self.image,
            self.glare_mask,
            self.depth_counts
        )
        mark(self.my_state_machine, "measure")
        if image_details == False:
            report(self.my_state_machine, "no plate")
            self._return_idle()
            return

        self.my_state_machine.change_state(
            PublishState(self.my_state_machine, image_details)
        )
