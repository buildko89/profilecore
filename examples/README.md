# ProfileCore examples

## Survey sample

```powershell
python .\examples\run_example.py
```

## VOC reviews

```powershell
python -m profilecore.cli `
  --input-csv examples/voc_reviews.csv `
  --config examples/voc_config.json `
  --text-col text `
  --q1-target satisfaction `
  --q1-features channel,product `
  --q2-target will_recommend `
  --q2-features channel,product
```

## Support tickets

```powershell
python -m profilecore.cli `
  --input-csv examples/support_tickets.csv `
  --config examples/support_config.json `
  --text-col text `
  --q1-target urgency `
  --q1-features category,region `
  --q2-target escalated `
  --q2-features category,region
```
