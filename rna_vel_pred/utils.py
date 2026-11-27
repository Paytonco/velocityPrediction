import os
import sys
from pathlib import Path

import torch.nn.functional as F


DIR_ROOT = Path(__file__).resolve().parent.parent
DIR_OUT = Path('/home/ttransue/out/django-velocityPrediction')
DIR_RUNS = DIR_OUT/'runs'


def initialize_django_in_notebook(settings_module='project.settings', project_dir=DIR_ROOT):
    # Add the project root to the sys.path so you can import your Django app modules
    sys.path.append(str(project_dir))

    # Set your settings module and allow async operations
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', settings_module)
    os.environ.setdefault('DJANGO_ALLOW_ASYNC_UNSAFE', 'true')

    import django
    django.setup()


def normalize(input, dim=1, eps=1e-7):
    return F.normalize(input, dim=dim, eps=eps)


def mv(mat, vec):
    return (vec[:, None] @ mat.mT).squeeze(1)


def vcos(vec1, vec2):
    return (vec1 * vec2).sum(1)


def vsin(vec1, vec2):
    return vec1[:, 0] * vec2[:, 1] - vec1[:, 1] * vec2[:, 0]


def vangle(vec1, vec2, cos=None, sin=None):
    if cos is None:
        cos = vcos(vec1, vec2)
    if sin is None:
        sin = vsin(vec1, vec2)
    return sin.sign() * cos.acos()
