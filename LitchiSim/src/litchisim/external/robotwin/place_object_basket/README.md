# RoboTwin `place_object_basket`

Formal LitchiSim migration of the pinned RoboTwin 2.0 task, generalized to the
frozen new-object cohort. It controls both Aloha arms with the original
14-value absolute-qpos interface. The target arm is randomized on reset and the
basket is manipulated by the opposite arm.

The exact success predicate is the conjunction of basket lift, target lift,
basket upright dot product, upstream L1 target/basket distance, target not in
table contact, and target in basket contact. Contact clauses read the MJWarp
contact manifold; they are not distance approximations.

External inputs are required:

- pinned Aloha collision assets;
- official `110_basket` variants 0 and 1;
- the exact frozen roots for `cube_blue`, `mouse`, and `pillbottle`.

Example headless registration/listing:

```bash
export LITCHISIM_ROBOTWIN_ASSETS=data/runtime/local/robotwin/dataset
export LITCHISIM_PLACE_BASKET_TARGET_ROOT=data/runtime/local/robotwin/models_frozen
litchisim rl smoke --registration-module \
  litchisim.external.robotwin.place_object_basket.register \
  --task LitchiSim-RoboTwin-PlaceObjectBasket-v0 \
  --device cuda:0 --num-envs 1 --policy zero --steps 2
```

Condition A is the default. Conditions B/C require explicit pre-split evidence.
Synthetic refinement is accepted only with the label `synthetic_proxy`; it can
never satisfy a validated real-data refinement claim. Condition C requires a held-out-
validated tactile calibration profile and deliberately fails until a calibrated
Aloha taxel topology and actual tactile records are supplied.
