import os

import numpy as np
import torch
import tqdm
from library.services.app_utils import Annotation
from pedalboard.io import AudioFile
from whisperx.audio import SAMPLE_RATE, load_audio
from whisperx.vads import Pyannote


class Chunker:
    def __init__(
        self, chunk_length_sec=600, device="cuda:0", vad_onset=0.500, vad_offset=0.363
    ):
        """Initialize chunker with specified parameters.

        Args:
            chunk_length_sec (int, optional): Length of each chunk in seconds. Defaults to 600.
            device (str, optional): Device to run VAD on. Defaults to "cuda:0".
            vad_onset (float, optional): VAD onset threshold. Defaults to 0.500.
            vad_offset (float, optional): VAD offset threshold. Defaults to 0.363.

        PS:
        1. HuggingFace weights are required for VAD.
        Location: gs://speechmatic-production-assets/model_hub/huggingface/hub
        Put into: ~/.cache/huggingface/hub
        2. Pyannote VAD model required for VAD.
        Location: https://github.com/go2chayan/whisperX/tree/main/whisperx/assets
        Put into: [Automatically copied while installing whisperX from the above location]
        """
        self.chunk_length_sec = chunk_length_sec
        self.temp_dir = "./temp_chunks"
        os.makedirs(self.temp_dir, exist_ok=True)

        # Initialize VAD model during chunker initialization
        self.device = torch.device(device)
        self.vad_options = {"vad_onset": vad_onset, "vad_offset": vad_offset}
        self.vad_model = Pyannote(device=self.device, **self.vad_options)

    def __call__(self, audio_filepath: str, clean_after=True):
        """Split audio file into chunks of specified length.

        Args:
            audio_filepath (str): Path to the audio file.
            clean_after (bool, optional): Delete chunks after processing. Defaults to True.

        Yields:
            tuple: (chunk_filepath, start_time)
        """
        with AudioFile(audio_filepath).resampled_to(16_000) as f:
            total_frames = f.frames
            sample_rate = f.samplerate
            chunk_length_frames = self.chunk_length_sec * sample_rate

            for start_frame in tqdm.tqdm(range(0, total_frames, chunk_length_frames)):
                end_frame = min(start_frame + chunk_length_frames, total_frames)
                chunk_data = f.read(end_frame - start_frame)
                chunk_data = np.mean(chunk_data, axis=0)
                start_time = start_frame / float(sample_rate)
                end_time = end_frame / float(sample_rate)
                chunk_filename = f"{os.path.splitext(os.path.basename(audio_filepath))[0]}_{start_time:0.4f}_{end_time:0.4f}.wav"
                chunk_filepath = os.path.join(self.temp_dir, chunk_filename)

                with AudioFile(chunk_filepath, "w", sample_rate) as chunk_file:
                    chunk_file.write(chunk_data)

                yield chunk_filepath, start_time

                if clean_after:
                    os.remove(chunk_filepath)

    def chunk_by_annotation(
        self,
        audio_filepath: str,
        annotation: Annotation,
        batch_size=750,
        clean_after=True,
    ):
        """Split audio file based on annotation regions.

        Args:
            audio_filepath (str): Path to the audio file.
            annotation (Annotation): Annotation object with regions.
            batch_size (int, optional): Number of chunks per batch. Defaults to 500.
            clean_after (bool, optional): Delete chunks after processing. Defaults to True.

        Yields:
            list: Batch of chunk information dictionaries.
        """
        with AudioFile(audio_filepath).resampled_to(16_000) as f:
            total_frames = f.frames
            sample_rate = f.samplerate

            batch = []
            for i, a_region in enumerate(tqdm.tqdm(annotation["regions"])):
                start_time = a_region["start"]
                end_time = a_region["end"]

                start_frame = max(0, int(start_time * sample_rate))
                end_frame = min(int(end_time * sample_rate), total_frames)

                if end_frame <= start_frame:
                    continue

                chunk_filename = f"{os.path.splitext(os.path.basename(audio_filepath))[0]}_{start_time:0.4f}_{end_time:0.4f}.mp3"
                chunk_filename = os.path.join(self.temp_dir, chunk_filename)

                f.seek(start_frame)
                data = f.read(end_frame - start_frame)

                with AudioFile(
                    chunk_filename, "w", sample_rate, f.num_channels
                ) as out_f:
                    out_f.write(data)

                batch.append({"chunk_file": chunk_filename, "chunk_id": i})

                if i % batch_size == (batch_size - 1) or i == (
                    len(annotation["regions"]) - 1
                ):
                    yield batch
                    if clean_after:
                        for a_file in batch:
                            os.remove(a_file["chunk_file"])
                    batch = []

    def vad_chunks(
        self, audio_filepath: str, chunk_size: int = 30, clean_after: bool = True
    ):
        """Split audio using Voice Activity Detection (VAD).

        Args:
            audio_filepath (str): Path to the audio file
            chunk_size (int, optional): Minimum chunk size in seconds. Defaults to 30.
            clean_after (bool, optional): Delete chunks after yielding. Defaults to True.

        Yields:
            tuple: (chunk_filepath, start_time, end_time)
        """
        # Load and preprocess audio
        audio = load_audio(audio_filepath)
        waveform = Pyannote.preprocess_audio(audio)

        # Get VAD segments using pre-initialized model
        vad_segments = self.vad_model(
            {"waveform": waveform, "sample_rate": SAMPLE_RATE}
        )
        vad_segments = Pyannote.merge_chunks(
            vad_segments,
            chunk_size=chunk_size,
            onset=self.vad_options["vad_onset"],
            offset=self.vad_options["vad_offset"],
        )

        # Process each segment
        with AudioFile(audio_filepath).resampled_to(16_000) as f:
            sample_rate = f.samplerate
            for segment in vad_segments:
                start_time = float(segment["start"])
                end_time = float(segment["end"])
                start_frame = int(start_time * sample_rate)
                end_frame = int(end_time * sample_rate)

                chunk_filename = (
                    f"{os.path.splitext(os.path.basename(audio_filepath))[0]}"
                    f"_{start_time:0.4f}_{end_time:0.4f}_vad.wav"
                )
                chunk_filepath = os.path.join(self.temp_dir, chunk_filename)

                f.seek(start_frame)
                data = f.read(end_frame - start_frame)
                with AudioFile(
                    chunk_filepath, "w", sample_rate, f.num_channels
                ) as out_f:
                    out_f.write(data)

                yield chunk_filepath, start_time, end_time

                if clean_after:
                    os.remove(chunk_filepath)
