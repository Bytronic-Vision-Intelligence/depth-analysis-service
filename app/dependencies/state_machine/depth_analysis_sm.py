from .base_functions.state_machine import StateMachine
from dependencies.mqtt.mqtt_functions import MQTTClient, MQTTConfig
from dependencies.mqtt.topic import Topic
from .idle_state import IdleState
from dependencies.camera_images.receiver import CameraImageReceiver
from dependencies.feature_functions import FeatureExtraction, parse_depth_counts, parse_depth_method
from dependencies.raw_capture import parse_save_raw
from logging import getLogger

logger = getLogger(__name__)

CAMERA_FORMATS = ("legacy", "new")


class DepthAnalysisSM(StateMachine):
    ''''''
    def __init__(self, config:dict):
        super().__init__()
        self.service_id = config.get("service_id", "database_1")
        self.mqtt_client = self.__create_mqtt_client(config)
        image_options = config.get("image_options") or {}
        # "new" reads camera-service-new images (shared memory, or MQTT binary frames); absent = legacy
        self.camera_format = str(image_options.get("camera_format", "legacy")).lower()
        if self.camera_format not in CAMERA_FORMATS:
            raise ValueError(f"Error : image_options.camera_format must be one of {CAMERA_FORMATS}, not {self.camera_format!r}")
        self.topics = self.__create_topic_listners(config, raw_image_topic="receive_depth_image" if self.camera_format == "new" else None)
        self.blocking_subscribers = self.__get_blocking_subscribers(self.topics)
        self.ui_request = self.__get_topic(self.topics,"receive_depth_image")
        self.service_output = self.__get_topic(self.topics, "send_depth_analysis")
        
        self.region_of_interest = image_options.get("region_of_interest")
        # [x, y] size of one pixel in mm, y is the line pitch divided by the camera's interpolate_y
        self.pixel_pitch_mm = image_options.get("pixel_pitch_mm")
        if self.pixel_pitch_mm is None:
            raise ValueError("Error : image_options.pixel_pitch_mm must be set in the config as [x, y] in mm")
        # raw LJ-S counts: mm = (count - zero) * mm_per_count, 0 = no reading; None when images are in mm
        self.depth_counts = parse_depth_counts(image_options.get("depth_counts"))
        # how depth is taken from the subject's heights (feature_functions.parse_depth_method)
        self.depth_method = parse_depth_method(image_options.get("depth_method"))
        # built once, so every measurement setting is checked here at start-up
        self.extractor = FeatureExtraction(self.pixel_pitch_mm, depth_counts=self.depth_counts, depth_method=self.depth_method,
                                           depth_profile=image_options.get("depth_profile"),
                                           floor_calibration=image_options.get("floor_calibration"),
                                           edge_check=image_options.get("edge_check"))
        # opt-in: keep every depth image as received (dependencies.raw_capture)
        self.raw_capture = parse_save_raw(image_options.get("save_raw"))
        if self.raw_capture is not None:
            logger.info("Saving every depth image to %s", self.raw_capture.directory)
        self.camera_receiver = None
        if self.camera_format == "new":
            self.camera_receiver = CameraImageReceiver(
                self.ui_request.queue, self.ui_request.topic,
                acknowledge=self.__read_acknowledge(image_options),
            )
            logger.info("Reading depth images from camera-service-new on %s", self.ui_request.topic)
        # message_id of the instruction the depth image was captured for, passed on with the result
        self.message_id = None
        self.state = IdleState(self)

    @staticmethod
    def __read_acknowledge(image_options: dict) -> bool:
        '''image_options.acknowledge: a real true/false, default true. A quoted "false" would read as
        true and this service would free the camera's slots before the other reader had them'''
        acknowledge = image_options.get("acknowledge", True)
        if not isinstance(acknowledge, bool):
            raise ValueError(f"Error : image_options.acknowledge must be true or false (unquoted), not {acknowledge!r}")
        return acknowledge

    @staticmethod
    def __create_topic_listners(config:dict, raw_image_topic:str = None):
        '''creates a set of listners for the given topics and adds
        qeueue objects to the dictionary as well as reference to the thread
        '''
        broker = config.get('mqtt')
        topics = config.get("topics")
        topic_list = {}
        for topic in topics:
            topic_new = Topic(broker, topic, raw=topic.get('name') == raw_image_topic)
            topic_list[f"{topic.get('name')}"] = topic_new
        return topic_list

    @staticmethod
    def __create_mqtt_client(config:dict):
        '''creates an mqtt client object from the config'''
        broker_details = config.get("mqtt")
        
        mqtt_config = MQTTConfig(
            host=broker_details["mqtt_ip"], 
            port=broker_details["mqtt_port"]
        )
        client = MQTTClient(mqtt_config)
        client.connect()
        return client

    @staticmethod
    def __get_topic(topic_dict:dict, topic_name:str)-> Topic:
        '''returns the topic associated with the key value
        Args:
            topic_dict: a dictionary of topics, one value needs to be "name"
            topic_name: the name to search within the topic list
        Returns:
            the topic object accosiated with the name
        '''
        return topic_dict.get(topic_name)

    @staticmethod
    def __get_blocking_subscribers(topics):
        '''returns a list of topics that are not triggers and will block
        functionality until data is received
        Args:
            config: the microservice config containing a correctly formatted topics section
        returns
            a list of topics
        '''
        blocking_subscribers = []
        for topic in topics:
            topic = topics.get(topic)
            if not topic.is_subscribe or topic.is_trigger: continue
            blocking_subscribers.append(topic)
        return blocking_subscribers