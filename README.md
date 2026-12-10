# immoscore-mlops
# mem

## Règle de promotion

Un modèle n'est promu (alias `@champion`) que s'il satisfait, d'après `params.yaml` :

- RMSE de test <= 35 000 $ (`promotion.rmse_max`)
- erreur du quartile le moins cher <= 1,5 fois l'erreur globale (`promotion.ratio_quartile_max`)

Ces conditions sont vérifiées par `pytest`. Le modèle enregistré est
`immoscore-price-estimator`, et il est chargé par son alias :
`models:/immoscore-price-estimator@champion`.
