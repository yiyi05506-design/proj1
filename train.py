import torch
from pytorch_lightning import LightningDataModule, LightningModule, Trainer
from src.discriminator import DiscriminatorEBENMultiScales
from src.eben_f import EBEN
from src.generator_iccrn import GeneratorEBEN
from src.librispeech_datamodule import CustomLibriSpeechDM
from pytorch_lightning.callbacks import ModelCheckpoint

def train():
    """actual training function"""

    # Instantiate datamodule
    datamodule: LightningDataModule = CustomLibriSpeechDM(
        path_to_dataset="/ddnstor/imu_tgs1/bht/project/ebencplx/mls_french/",
        sr_standard=16000,
        bs_train=8,
        len_seconds_train=2,
        num_workers=4,
    )

    # Instantiate EBEN
    generator: torch.nn.Module = GeneratorEBEN(
        m=4, # decimation factor of PQMF
        n=32,  # PQMF kernel size
        p=1   # number of informative bands
    )


    discriminator: torch.nn.Module = DiscriminatorEBENMultiScales(
        q=4  # number of bands refined by PQMF discriminators
    )  

    eben: LightningModule = EBEN(
        generator=generator, discriminator=discriminator, lr=0.0003, betas=(0.5, 0.9)
    )

    trainer: Trainer = Trainer(
        gpus=2,
        strategy="ddp",
        max_epochs=1000,
        enable_checkpointing=True,
        logger=True,
        limit_val_batches=0,
        #resume_from_checkpoint = "/ddnstor/imu_tgs1/bht/project/eben-iccrn-window4/lightning_logs/version_4/checkpoints/epoch=35-step=580967.ckpt"
    )

    # Fit
    trainer.fit(model=eben, datamodule=datamodule)


if __name__ == "__main__":
    train()
