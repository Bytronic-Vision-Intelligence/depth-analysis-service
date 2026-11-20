from queue import Queue
from .image_bytes_store_class import ImageBytesStoreClass

class Topic():
    '''a class to host topics and their associated information making
    it easier to control multiple topics from a list'''
    def __init__(self,broker:dict, details:dict, raw:bool = False):
        self.broker = broker
        self.name = details["name"]
        self.topic = details["topic"]
        self.is_subscribe = details["is_subscribe"]
        self.is_trigger = details["is_trigger"]
        self.queue = Queue()
        #: queue (topic, bytes) of every message on the topic and its /<n> chunk topics (camera-service-new images)
        self.raw = raw
        #: camera image bytes sent on <topic>/bytes (publish_bytes), filed by message_id
        self.image_bytes = ImageBytesStoreClass()
        self.thread = None
        self.timeout = details.get("timout", 10)
        if self.is_subscribe:
            self.__create_listner()

    def __create_listner(self):
        '''creates a listner thread and queue'''
        from .mqtt_functions import start_subscribe_thread
        self.thread = start_subscribe_thread(
            self.broker["mqtt_ip"], 
            self.broker["mqtt_port"], 
            self.topic, 
            self.queue,
            None,
            image_bytes=self.image_bytes,
            raw=self.raw,
        )

    def attach_image(self, message):
        """Swap a camera packet's "image": true/false for its strips' bytes; other messages pass through."""
        return self.image_bytes.attach(message, self.topic, self.timeout)
