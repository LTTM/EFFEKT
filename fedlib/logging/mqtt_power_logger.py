# power_monitor.py
import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import mlflow
import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

# Add system path to import the modules when the script is executed as main
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from fedlib.logging.logger import Logger, log2logger, safe_mlflow_run

# Define the logger to use
logger = Logger(name=__name__, level="info").get_logger()


# Define what to export
__all__ = ["PowerMonitor"]


class PowerMonitor:
    """
    Monitoring power consumptions via MQTT from smart plugs (e.g., Tasmota).
    Logs data to a CSV file and MLflow.

    Args:
        mqtt_broker (str): Address of the MQTT broker.
            Default is 'localhost'.
        mqtt_port (int): Port of the MQTT broker.
            Default is 1883.
        log_interval (int): Interval in seconds to log data to CSV.
            N.B. it is not the one of MQTT messages, but how often to log to CSV.
            Default is 10.
    """

    def __init__(
        self,
        mqtt_broker="localhost",
        mqtt_port=1883,
        log_interval=10,
        log_power2console=False,
    ) -> None:

        # MQTT client setup
        self.client = mqtt.Client(CallbackAPIVersion.VERSION2)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

        # MQTT broker parameters
        self.mqtt_broker = mqtt_broker
        self.mqtt_port = mqtt_port

        # Power data storage
        self.current_power = {}

        # Monitoring control
        self.running = False
        self.csv_file = None
        self.log_interval = log_interval
        self.round_counter = 0

        # MLFLOW run data
        # (assumes MLflow run is already started externally)
        self.mlflow_run_name = None
        self.mlflow_run_id = None

        # Log power to console flag
        self.log_power2console = log_power2console

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        """
        Callback for MQTT connection

        Args:
            client: The MQTT client instance.
            userdata: The private user data.
            flags: Response flags sent by the broker.
            reason_code: The connection result.
            properties: MQTT v5.0 properties.

        Returns:
            None
        """

        if reason_code.is_failure:
            logger.error(f"❌ PowerMonitor connection failed: {reason_code}")
        else:
            logger.info(f"✅ PowerMonitor connected to MQTT at {self.mqtt_broker}")

            # Subscribe to all telemetry SENSOR topics
            client.subscribe("tele/+/SENSOR")

    def _on_message(self, client, userdata, msg) -> None:
        """
        Callback for MQTT messages

        Args:
            client: The MQTT client instance.
            userdata: The private user data.
            msg: The received MQTT message.

        Returns:
            None
        """

        # Parse the message payload
        try:
            data = json.loads(msg.payload)

            # Check if the message contains ENERGY data
            if "ENERGY" in data:
                device = msg.topic.split("/")[1]
                self.current_power[device] = {
                    "power": data["ENERGY"]["Power"],
                    "voltage": data["ENERGY"]["Voltage"],
                    "current": data["ENERGY"]["Current"],
                    "total_kwh": data["ENERGY"]["Total"],
                    "timestamp": datetime.now(),
                }
                if self.log_power2console:
                    logger.info(f"⚡ {device}: {data['ENERGY']['Power']}W")
        except Exception as e:
            logger.warning(f"⚠️  PowerMonitor parse error: {e}")

    def start(
        self,
        csv_file: Optional[Union[Path, str]] = None,
        mlflow_run_name: Optional[str] = None,
        mlflow_run_id: Optional[str] = None,
    ) -> None:
        """
        Avvia monitoring in background

        Args:
            csv_file (Optional[Union[Path, str]]): Path to the CSV file to log data.
                if None, CSV logging is disabled.
                Default is None.
            mlflow_run_name (Optional[str]): MLflow run name.
                If None, MLflow logging is disabled.
                Default is None.
            mlflow_run_id (Optional[str]): MLflow run ID.
                If None, MLflow logging is disabled.
                Default is None.

        Returns:
            None
        """

        # Parse the CSV file path
        if csv_file is not None:
            csv_file = Path(csv_file)

        # Save the CSV file path in class object
        self.csv_file = csv_file

        # Initialize the CSV file if needed
        if csv_file:
            self._init_csv()

        # Save MLflow run data
        self.mlflow_run_name = mlflow_run_name
        self.mlflow_run_id = mlflow_run_id

        # Start the MQTT client in a background thread
        self.running = True
        try:
            # Connect to the MQTT broker
            self.client.connect(self.mqtt_broker, self.mqtt_port, 60)

            # Start the client loop
            self.client.loop_start()

            # Start the MQTT loop in a separate thread
            self.log_thread = threading.Thread(target=self._logging_loop, daemon=True)
            self.log_thread.start()
            logger.info(
                f"🔌 PowerMonitor started (broker: {self.mqtt_broker}:{self.mqtt_port})"
            )
        except Exception as e:
            logger.error(f"❌ Cannot connect to MQTT: {e}")
            self.running = False

    def _logging_loop(self) -> None:
        """
        Loop to maintain MQTT connection and log data periodically.

        Args:
            None

        Returns:
            None
        """

        # Initialize last log time
        last_log_time = time.time()

        # Main loop
        while self.running:
            # Sleep briefly to avoid busy waiting
            time.sleep(0.1)

            # Log to CSV and MLflow at defined intervals
            current_time = time.time()
            if current_time - last_log_time >= self.log_interval:
                if self.csv_file and self.current_power:
                    self.log_power(self.round_counter)
                    self.round_counter += 1
                last_log_time = current_time

    def stop(self) -> None:
        """
        Stop monitoring

        Args:
            None

        Returns:
            None
        """

        # Inform the MQTT loop to stop
        self.running = False

        # Wait for the logging thread to finish (with timeout)
        if self.log_thread is not None and self.log_thread.is_alive():
            self.log_thread.join(timeout=5.0)
            if self.log_thread.is_alive():
                logger.warning("⚠️  Log thread did not terminate in time")

        # Stop the MQTT client
        self.client.loop_stop()
        self.client.disconnect()

        logger.info("🔌 PowerMonitor stopped")

    def _init_csv(self) -> None:
        """
        Initialize the CSV file by writing the header

        Args:
            None

        Returns:
            None
        """

        if self.csv_file:
            with open(self.csv_file, "w") as f:
                f.write(
                    "timestamp,round,device,power_watts,voltage,current,total_kwh\n"
                )

    def get_total_power(self) -> float:
        """
        Total power across all devices

        Args:
            None

        Returns:
            float: Total power in watts
        """

        # If no data, return 0
        if not self.current_power:
            return 0.0

        # Sum all device powers
        return sum(d["power"] for d in self.current_power.values())

    def get_device_power(self, device_name: str) -> float:
        """
        Power of a specific device

        Args:
            device_name (str): Name of the device

        Returns:
            float: Power of the device in watts
        """

        return self.current_power.get(device_name, {}).get("power", 0.0)

    def log_to_mlflow(self, round_num: int) -> None:
        """
        Log su MLflow

        Args:
            round_num (int): Round number for logging

        Returns:
            None
        """

        # Check if MLflow run is active
        if (
            self.mlflow_run_id is None
            and self.mlflow_run_name is None
            and mlflow.active_run() is None
        ):
            logger.warning("⚠️  No active MLflow run, skipping power logging on MLFlow")
            return

        # Avoid logging if no data
        if not self.current_power:
            print("⚠️  No power data available")
            return

        # Define logger config
        logger_service = {
            "mlflow": {
                "run_name": self.mlflow_run_name,
                "run_id": self.mlflow_run_id,
            }
        }

        # Compute and update all metrics
        metrics = {}
        category = "Power Monitoring"

        # Log total power
        metrics[f"{category}/power_total_watts"] = self.get_total_power()

        # Log individual device power
        for device, data in self.current_power.items():
            metrics[f"{category}/power_{device}_watts"] = data["power"]
            metrics[f"{category}/voltage_{device}"] = data["voltage"]
            metrics[f"{category}/current_{device}"] = data["current"]

        # Check if should be used save logger or not
        mlflow_safe_log = os.environ.get("MLFLOW_SAFE_LOG", "0")
        if mlflow_safe_log == "1":
            mlflow_log_func = safe_mlflow_run
        else:
            mlflow_log_func = mlflow.start_run

        # Log all metrics to MLflow
        with mlflow_log_func(
            run_id=self.mlflow_run_id,
            run_name=self.mlflow_run_name,
            log_system_metrics=False,
        ):
            log2logger(
                logger_service=logger_service,
                data=metrics,
                epoch=round_num,
                logger=logger,
            )

    def log_to_csv(self, round_num: int) -> None:
        """
        Log su CSV - scrive tutti i device correnti

        Args:
            round_num (int): Round number for logging

        Returns:
            None
        """

        # Avoid logging if no data or no CSV file
        if not self.csv_file or not self.current_power:
            return

        # Write data for all devices
        for device, data in self.current_power.items():
            self._write_csv_row(device, data, round_num)

    def _write_csv_row(self, device: str, data: dict, round_num: int) -> None:
        """
        Scrive una singola riga nel CSV

        Args:
            device (str): Device name
            data (dict): Power data for the device
            round_num (int): Round number for logging

        Returns:
            None
        """

        # Avoid logging if no CSV file
        if not self.csv_file:
            return

        # Write the data row
        timestamp = data.get("timestamp", datetime.now()).isoformat()
        with open(self.csv_file, "a") as f:
            f.write(
                f"{timestamp},{round_num},{device},"
                f"{data['power']},{data['voltage']},"
                f"{data['current']},{data['total_kwh']}\n"
            )

    def log_power(self, round_num: int) -> None:
        """
        Log sia su MLflow che CSV

        Args:
            round_num (int): Round number for logging

        Returns:
            None
        """

        # Log to both MLflow
        if self.mlflow_run_id or self.mlflow_run_name:
            self.log_to_mlflow(round_num)
        elif round_num == 0:
            logger.info("⚠️  MLflow logging disabled")

        # Log to CSV
        if self.csv_file:
            self.log_to_csv(round_num)
        elif round_num == 0:
            logger.info("⚠️  CSV logging disabled")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Monitor power consumption via MQTT from smart plugs"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="localhost",
        help="MQTT broker URL (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=1883,
        help="MQTT broker port (default: 1883)",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=1,
        help="Log interval in seconds (default: 1)",
    )
    args = parser.parse_args()

    monitor = PowerMonitor(
        mqtt_broker=args.url,
        mqtt_port=args.port,
        log_interval=args.log_interval,
        log_power2console=True,
    )
    monitor.start(csv_file="power_log.csv")

    try:
        while True:
            pass  # Mantieni il monitor attivo
    except KeyboardInterrupt:
        monitor.stop()
