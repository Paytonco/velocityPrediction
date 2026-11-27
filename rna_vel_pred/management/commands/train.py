from django.conf import settings
from django.core.management.base import BaseCommand

from rna_vel_pred import train


class Command(BaseCommand):
    help = 'Train a single experiment'
    requires_migrations_checks = True

    def add_arguments(self, parser):
        parser.add_argument('alt_id', help='Alternative ID of the experiment to train')
        parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda', help='')

    def handle(self, *args, **options):
        train.train(
            settings.DIR_RUNS,
            settings.DIR_DATA,
            settings.DIR_DATA_PROCESSED,
            options['alt_id'],
            options['device'],
        )
