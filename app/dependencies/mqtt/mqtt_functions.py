from mqtt_client import MQTTClient, MQTTConfig
from .image_bytes_store_class import ImageBytesStoreClass, bytes_topic_for
import threading
from queue import Empty, Queue
from .topic import Topic
from json import loads
from logging import debug, info, warning

def check_for_messages(topic:Topic):
    '''Checks the queue for each of the trigger topics and returns the message when any of them have received one
    Args:
        triggers: a dictionary of topics
        is_blocking: a boolean value that controls the blocking functionality
        timout: a float that determines the timout in s
    Returns:
        message: the message received from the trigger as dictionary'''

    if not topic:
        raise ValueError("Error : trigger cannot be empty")
    message = {"image": None}

    if topic.is_subscribe and not topic.is_trigger:
        try:
            return topic.attach_image(loads(topic.queue.get(block = True, timeout=topic.timeout)))
        except Empty:
            warning("No message on %s within %s s", topic.topic, topic.timeout)
        except (ValueError, TypeError) as error:
            warning("Unreadable message on %s: %s", topic.topic, error)

    try:
        message = topic.attach_image(loads(topic.queue.get_nowait()))
    except Empty:
        pass    # nothing waiting: the normal case on every idle tick, so not logged
    except (ValueError, TypeError) as error:
        # one bad message must not stop the service (R3.8)
        warning("Unreadable message on %s: %s", topic.topic, error)

    return message

def start_subscribe_thread(ip: str, port: int, topic: str, queue: Queue, stop_event: threading.Event,
                           image_bytes: "ImageBytesStoreClass | None" = None) -> threading.Thread:
    """Run `subscribe_listener` on a daemon thread.

    Args:
        ip: broker address.
        port: broker port.
        topic: the topic to watch.
        queue: queue used to hand payloads back to the main thread.
        stop_event: shared shutdown signal.
    Returns:
        thread: the started daemon thread.
    """
    thread = threading.Thread(
        target=subscribe_listener,
        args=(ip, port, topic, queue, stop_event, image_bytes),
        daemon=True,
    )
    thread.start()
    return thread

def subscribe_listener(ip: str, port: int, trigger_topic: str, result_queue: Queue, stop_event: threading.Event,
                       image_bytes: "ImageBytesStoreClass | None" = None):
    """Connect to a broker and feed every message on `trigger_topic` into a queue.

    Args:
        ip: broker address.
        port: broker port.
        trigger_topic: the topic to watch.
        result_queue: queue used to hand payloads back to the main thread.
        stop_event: shared shutdown signal (reserved; the client owns its loop).
        image_bytes: when given, image bytes on `<trigger_topic>/bytes` are filed here
            (camera-service publish_bytes); the main thread pairs them with their JSON packet.
    """
    config = MQTTConfig(host=ip, port=port)
    client = MQTTClient(config)
    client.connect()

    def _on_message(topic: str, payload: str) -> None:
        """Hand a received payload to the main thread."""
        debug("Request received on %s", topic)   # every message, on the network thread (R4.7)
        result_queue.put(payload)

    client.subscribe(trigger_topic, _on_message)
    bytes_topic = bytes_topic_for(trigger_topic) if image_bytes is not None else None
    if bytes_topic:
        client.subscribe(bytes_topic, lambda _topic, payload: image_bytes.put(payload))
