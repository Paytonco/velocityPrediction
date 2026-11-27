import json
from pathlib import Path

from django.apps import AppConfig
from django.core.management import call_command
from django.db import transaction
from django.db.models.signals import post_migrate


def record_git_commit(**kwargs):
    call_command('record_git_commit')


def create_parameters_and_groups(**kwargs):
    from django_experiment_tracker.models import Parameter, ParameterGroup

    using = kwargs.get('using', 'default')
    definitions_path = Path(__file__).with_name('parameters.json')
    with definitions_path.open(encoding='utf-8') as definitions_file:
        definitions = json.load(definitions_file)

    parameter_definitions = {
        definition['name']: definition
        for definition in definitions['parameters']
    }
    groups = definitions['parameter_groups']
    for group_definition in groups:
        undefined_parameters = (
            set(group_definition['parameters']) - parameter_definitions.keys()
        )
        if undefined_parameters:
            names = ', '.join(sorted(undefined_parameters))
            raise ValueError(
                f"Parameter group {group_definition['name']!r} references "
                f"undefined parameters: {names}."
            )

    with transaction.atomic(using=using):
        parameters = {}
        for name, definition in parameter_definitions.items():
            parameter, _ = Parameter.objects.using(using).get_or_create(
                parameter_name=name,
                defaults={
                    'parameter_description': definition['description'],
                    'parameter_type': definition['type'],
                    'parameter_default_value': definition['default'],
                },
            )
            if parameter.parameter_description != definition['description']:
                parameter.parameter_description = definition['description']
                parameter.save(
                    using=using,
                    update_fields=['parameter_description'],
                )
            parameters[name] = parameter

        for definition in groups:
            group, _ = ParameterGroup.objects.using(using).get_or_create(
                parameter_group_name=definition['name'],
                defaults={
                    'parameter_group_description': definition['description'],
                },
            )
            if group.parameter_group_description != definition['description']:
                group.parameter_group_description = definition['description']
                group.save(
                    using=using,
                    update_fields=['parameter_group_description'],
                )
            group.parameters.add(
                *(parameters[name] for name in definition['parameters'])
            )


class RnaVelPredConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'rna_vel_pred'

    def ready(self):
        post_migrate.connect(
            record_git_commit,
            sender=self,
            dispatch_uid='rna_vel_pred.record_git_commit',
        )
        post_migrate.connect(
            create_parameters_and_groups,
            sender=self,
            dispatch_uid='rna_vel_pred.create_parameters_and_groups',
        )
