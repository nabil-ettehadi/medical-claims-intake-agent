# Review: claim_0034

An 837P file, claim 1 in the file (CLM01 'PT3890441').

2 item(s) to check. Values with low confidence: 6.

## 1. file problem: NM108 'MI' is sent without NM109 (the subscriber's member ID): NM108 and NM109 come in pairs, and the ID is required

- `insured.id`: **null**

Segments (number in the file, then the segment):

```
   16  NM1*IL*1*CHEN*NOAH***SR*MI
```

## 2. claim problem: Line charges add up to the total: line charges add up to 966.00, but the total is 1016.00

- `service_lines[0].charges`: **240.0**
- `service_lines[1].charges`: **168.0**
- `service_lines[2].charges`: **318.0**
- `service_lines[3].charges`: **240.0**
- `total_charge`: **1016.0**

Segments (number in the file, then the segment):

```
   23  CLM*PT3890441*1016***10:B:1*Y*A*Y*Y
   26  SV1*HC:90834:95*240*UN*1***1:2
   29  SV1*HC:90832:95*168*UN*1***1:2
   32  SV1*HC:90837:95*318*UN*1***1:2
   35  SV1*HC:90834:95*240*UN*1***1:2
```
