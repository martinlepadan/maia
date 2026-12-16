from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base des modèles de données : champs inconnus refusés, comme `additionalProperties: false`.

    Un champ dont le nom JSON entre en conflit avec un attribut de pydantic porte un alias
    (ex. `register_` pour `register`) ; la sérialisation utilise toujours les noms JSON.
    """

    model_config = ConfigDict(extra="forbid", validate_by_name=True, serialize_by_alias=True)
