# src/orchestration/scheduler.py
"""Pipeline scheduling utilities"""
import logging
import asyncio
from datetime import datetime, timedelta
from typing import Callable, Dict, Any

class PipelineScheduler:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.scheduled_tasks = {}
    
    async def schedule_periodic(self, task_name: str, task_func: Callable, interval_hours: int):
        """Schedule a task to run periodically"""
        self.logger.info(f"Scheduling task '{task_name}' to run every {interval_hours} hours")
        
        while True:
            try:
                await task_func()
                self.logger.info(f"Completed scheduled task: {task_name}")
            except Exception as e:
                self.logger.error(f"Error in scheduled task {task_name}: {str(e)}")
            
            await asyncio.sleep(interval_hours * 3600)  # Convert hours to seconds
    
    def schedule_once(self, task_name: str, task_func: Callable, delay_hours: int):
        """Schedule a task to run once after a delay"""
        async def delayed_task():
            await asyncio.sleep(delay_hours * 3600)
            try:
                await task_func()
                self.logger.info(f"Completed one-time task: {task_name}")
            except Exception as e:
                self.logger.error(f"Error in one-time task {task_name}: {str(e)}")
        
        asyncio.create_task(delayed_task())