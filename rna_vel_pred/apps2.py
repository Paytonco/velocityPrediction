import json
from pathlib import Path

from django.apps import AppConfig
from django.db import transaction
from django.db.models.signals import post_migrate


def create_parameters_and_groups(**kwargs):
    from django_experiment_tracker.models import Parameter, ParameterGroup

    using = kwargs.get('using', 'default')
    definitions_path = Path(__file__).with_name('parameters.json')
    with definitions_path.open() as definitions_file:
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
        parameter_created = {}
        for name, definition in parameter_definitions.items():
            parameters[name], parameter_created[name] = (
                Parameter.objects.using(using).get_or_create(
                    parameter_name=name,
                    defaults={
                        'parameter_description': definition['description'],
                        'parameter_type': definition['type'],
                        'parameter_default_value': definition['default'],
                    },
                )
            )

        parameter_groups = {}
        group_created = {}
        for definition in groups:
            name = definition['name']
            parameter_groups[name], group_created[name] = (
                ParameterGroup.objects.using(using).get_or_create(
                    parameter_group_name=name,
                    defaults={'parameter_group_description': definition['description']},
                )
            )

        for group_definition in groups:
            group_name = group_definition['name']
            group = parameter_groups[group_name]
            for parameter_name in group_definition['parameters']:
                if group_created[group_name] or parameter_created[parameter_name]:
                    group.parameters.add(parameters[parameter_name])


class RollingDaConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'rolling_da'

    def ready(self):
        post_migrate.connect(
            create_parameters_and_groups,
            sender=self,
            dispatch_uid='rolling_da.create_parameters_and_groups',
        )
