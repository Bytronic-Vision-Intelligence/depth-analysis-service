from dependencies.state_machine.depth_analysis_sm import DepthAnalysisSM
from dependencies import loadConfig, logging_setup
from dependencies.mqtt_log_handler_class import MqttLogHandlerClass
import argparse

#: <project>/<SERVICE_NAME>/<service_id>/logs
SERVICE_NAME = "depth_analysis"

def main(config_path:str):
    config = loadConfig.get_config(config_path)
    logging_setup.configure((config.get("logging") or {}).get("level", logging_setup.DEFAULT_LEVEL))
    MqttLogHandlerClass.attach(config, SERVICE_NAME)
    depth_analysis_sm = DepthAnalysisSM(config)
    while True:
        depth_analysis_sm.runtime()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="get config directory")
    parser.add_argument("--config", type= str, help="the location of the config file")
    args = parser.parse_args()
    config_path = args.config
    main(config_path)