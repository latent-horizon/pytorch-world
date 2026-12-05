from torch_world.losses.contrastive import info_nce
from torch_world.losses.koleo import koleo
from torch_world.losses.rdmreg import RDMReg
from torch_world.losses.regularizer import check_regularizer
from torch_world.losses.sigreg import SIGReg
from torch_world.losses.svreg import SVReg, slowness
from torch_world.losses.vicreg import VICReg

__all__ = ["RDMReg", "SIGReg", "SVReg", "VICReg", "check_regularizer", "info_nce", "koleo", "slowness"]
